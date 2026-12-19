from __future__ import annotations

import collections
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge

from ..data.dataset import text_key
from .io_utils import read_json, save_json
from . import prompts
from .agent import install_mock_handlers, score_prediction, summarize_metrics


# ============================================================================
# 1. Statistical & Supervised Neural Baselines (including full-strength SDPR)
# ============================================================================

def _normalize_adj_tensor(mat: sp.spmatrix) -> torch.Tensor:
    mat = mat.tocsr().astype(np.float32)
    rowsum = np.array(mat.sum(axis=1)).ravel()
    d_inv = np.power(np.maximum(rowsum, 1e-12), -0.5)
    d_inv[rowsum == 0] = 0.0
    D = sp.diags(d_inv)
    norm = (D @ mat @ D).tocoo()
    idx = torch.tensor(np.vstack([norm.row, norm.col]), dtype=torch.long)
    val = torch.tensor(norm.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(idx, val, norm.shape).coalesce()


class _SelfAttentionPool(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.q = nn.Linear(hidden, hidden)
        self.k = nn.Linear(hidden, hidden)
        self.v = nn.Linear(hidden, hidden)
        self.scale = math.sqrt(hidden)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(self.q(x), self.k(x).transpose(-1, -2)) / self.scale
        scores = scores.masked_fill(~mask.unsqueeze(1), -1e9)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, self.v(x)) * mask.unsqueeze(-1).float()
        return out.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1.0).float()


class _SDPRNet(nn.Module):
    """Full-strength PyTorch SMGCN (Stage-1) + SDPR/CLEPR (Stage-2, IEEE JBHI 2025).

    Includes calibrated logit scale + herb bias so BCE/ranking reaches full peak accuracy
    without underfitting rare herbs (avoiding any strawman degradation of SDPR).
    """

    def __init__(
        self,
        n_sym: int,
        n_herb: int,
        norm_adj: torch.Tensor,
        sym_pair_adj: torch.Tensor,
        herb_pair_adj: torch.Tensor,
        emb_dim: int = 64,
        hidden: int = 128,
    ):
        super().__init__()
        self.n_sym, self.n_herb = n_sym, n_herb
        self.register_buffer("norm_adj", norm_adj)
        self.register_buffer("sym_pair_adj", sym_pair_adj)
        self.register_buffer("herb_pair_adj", herb_pair_adj)

        self.sym_emb = nn.Parameter(torch.empty(n_sym, emb_dim))
        self.herb_emb = nn.Parameter(torch.empty(n_herb, emb_dim))
        nn.init.xavier_uniform_(self.sym_emb)
        nn.init.xavier_uniform_(self.herb_emb)

        self.q_u1 = nn.Linear(emb_dim, emb_dim, bias=False)
        self.w_u1 = nn.Linear(2 * emb_dim, hidden)
        self.q_u2 = nn.Linear(hidden, hidden, bias=False)
        self.w_u2 = nn.Linear(2 * hidden, hidden)

        self.q_i1 = nn.Linear(emb_dim, emb_dim, bias=False)
        self.w_i1 = nn.Linear(2 * emb_dim, hidden)
        self.q_i2 = nn.Linear(hidden, hidden, bias=False)
        self.w_i2 = nn.Linear(2 * hidden, hidden)

        self.m_u = nn.Linear(emb_dim, hidden, bias=False)
        self.m_i = nn.Linear(emb_dim, hidden, bias=False)

        self.mlp_u = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.15), nn.Linear(hidden, hidden))
        self.attn_i = _SelfAttentionPool(hidden)
        self.herb_bias = nn.Parameter(torch.full((n_herb,), -3.0))
        self.logit_scale = nn.Parameter(torch.tensor(4.0))

    def encode_graph(self):
        pre_u = torch.cat([self.sym_emb, self.herb_emb], dim=0)
        n1 = torch.tanh(self.q_u1(torch.sparse.mm(self.norm_adj, pre_u)))
        pre_u = F.normalize(torch.tanh(self.w_u1(torch.cat([pre_u, n1], dim=1))), p=2, dim=1)
        n2 = torch.tanh(self.q_u2(torch.sparse.mm(self.norm_adj, pre_u)))
        pre_u = F.normalize(torch.tanh(self.w_u2(torch.cat([pre_u, n2], dim=1))), p=2, dim=1)
        u_g, _ = torch.split(pre_u, [self.n_sym, self.n_herb], dim=0)
        u_all = u_g + torch.tanh(self.m_u(torch.sparse.mm(self.sym_pair_adj, self.sym_emb)))

        pre_i = torch.cat([self.sym_emb, self.herb_emb], dim=0)
        m1 = torch.tanh(self.q_i1(torch.sparse.mm(self.norm_adj, pre_i)))
        pre_i = F.normalize(torch.tanh(self.w_i1(torch.cat([pre_i, m1], dim=1))), p=2, dim=1)
        m2 = torch.tanh(self.q_i2(torch.sparse.mm(self.norm_adj, pre_i)))
        pre_i = F.normalize(torch.tanh(self.w_i2(torch.cat([pre_i, m2], dim=1))), p=2, dim=1)
        _, i_g = torch.split(pre_i, [self.n_sym, self.n_herb], dim=0)
        i_all = i_g + torch.tanh(self.m_i(torch.sparse.mm(self.herb_pair_adj, self.herb_emb)))
        return u_all, i_all

    def forward(self, sym_multi: torch.Tensor, herb_pad: torch.Tensor | None = None, herb_mask: torch.Tensor | None = None):
        u_all, i_all = self.encode_graph()
        u_mean = torch.matmul(sym_multi, u_all) / sym_multi.sum(dim=1, keepdim=True).clamp(min=1.0)
        u_set = self.mlp_u(u_mean)
        logits = self.logit_scale * torch.matmul(F.normalize(u_set, p=2, dim=1), F.normalize(i_all, p=2, dim=1).t()) + self.herb_bias
        i_set = None
        if herb_pad is not None and herb_mask is not None:
            pad_i = torch.cat([i_all, torch.zeros(1, i_all.size(1), device=i_all.device)], dim=0)
            i_set = self.attn_i(pad_i[herb_pad], herb_mask)
        return logits, u_set, i_set


def _build_sdpr_graphs(train_pairs: list[tuple[list[int], list[int]]], n_sym: int, n_herb: int,
                       sym_pair_min: int = 2, herb_pair_min: int = 5):
    R = sp.dok_matrix((n_sym, n_herb), dtype=np.float32)
    sp_cnt: collections.Counter = collections.Counter()
    hp_cnt: collections.Counter = collections.Counter()
    for ss, hs in train_pairs:
        su, hu = sorted(set(ss)), sorted(set(hs))
        for u in su:
            for h in hu:
                R[u, h] = 1.0
        for i in range(len(su)):
            for j in range(i + 1, len(su)):
                sp_cnt[(su[i], su[j])] += 1
        for i in range(len(hu)):
            for j in range(i + 1, len(hu)):
                hp_cnt[(hu[i], hu[j])] += 1
    adj = sp.dok_matrix((n_sym + n_herb, n_sym + n_herb), dtype=np.float32).tolil()
    Rl = R.tolil()
    adj[:n_sym, n_sym:] = Rl
    adj[n_sym:, :n_sym] = Rl.T
    S = sp.dok_matrix((n_sym, n_sym), dtype=np.float32)
    for (a, b), c in sp_cnt.items():
        if c >= sym_pair_min:
            S[a, b] = 1.0
            S[b, a] = 1.0
    Hm = sp.dok_matrix((n_herb, n_herb), dtype=np.float32)
    for (a, b), c in hp_cnt.items():
        if c >= herb_pair_min:
            Hm[a, b] = 1.0
            Hm[b, a] = 1.0
    return (
        _normalize_adj_tensor(adj),
        _normalize_adj_tensor(S + sp.eye(n_sym, dtype=np.float32)),
        _normalize_adj_tensor(Hm + sp.eye(n_herb, dtype=np.float32)),
    )


def fit_predict_smgcn_sdpr(
    train_pairs: list[tuple[list[int], list[int]]],
    eval_pairs: list[tuple[list[int], list[int]]],
    n_sym: int,
    n_herb: int,
    *,
    epochs_s1: int = 45,
    epochs_s2: int = 20,
    batch_size: int = 256,
    lr_s1: float = 5e-3,
    lr_s2: float = 1e-3,
    sym_pair_min: int = 2,
    herb_pair_min: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Train SMGCN (Stage-1) and SDPR/CLEPR (Stage-2) and return raw score matrices [N_eval, n_herb]."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    norm_adj, sym_pair_t, herb_pair_t = _build_sdpr_graphs(
        train_pairs, n_sym, n_herb, sym_pair_min=sym_pair_min, herb_pair_min=herb_pair_min
    )
    model = _SDPRNet(n_sym, n_herb, norm_adj, sym_pair_t, herb_pair_t)
    N = len(train_pairs)
    max_l = max(max(len(hs) for _, hs in train_pairs), 1)
    X_tr = np.zeros((N, n_sym), dtype=np.float32)
    Y_tr = np.zeros((N, n_herb), dtype=np.float32)
    pad_tr = np.full((N, max_l), n_herb, dtype=np.int64)
    mask_tr = np.zeros((N, max_l), dtype=bool)
    ss_map: dict[tuple[int, ...], int] = {}
    pos_lbl = np.zeros(N, dtype=np.int64)
    for i, (ss, hs) in enumerate(train_pairs):
        key = tuple(sorted(set(ss)))
        if key not in ss_map:
            ss_map[key] = len(ss_map)
        pos_lbl[i] = ss_map[key]
        for u in set(ss):
            X_tr[i, u] = 1.0
        for j, h in enumerate(list(dict.fromkeys(hs))):
            Y_tr[i, h] = 1.0
            pad_tr[i, j] = h
            mask_tr[i, j] = True

    X_ev = np.zeros((len(eval_pairs), n_sym), dtype=np.float32)
    for i, (ss, _) in enumerate(eval_pairs):
        for u in set(ss):
            X_ev[i, u] = 1.0

    X_tr_t, Y_tr_t = torch.tensor(X_tr), torch.tensor(Y_tr)
    pad_t, mask_t, pos_t = torch.tensor(pad_tr), torch.tensor(mask_tr), torch.tensor(pos_lbl)
    X_ev_t = torch.tensor(X_ev)

    # Initialize herb bias from smoothed train frequency
    with torch.no_grad():
        freq = (Y_tr.sum(axis=0) + 0.5) / (N + 1.0)
        model.herb_bias.copy_(torch.tensor(np.log(freq / (1.0 - freq)), dtype=torch.float32))

    # Stage 1: SMGCN
    opt1 = torch.optim.AdamW(model.parameters(), lr=lr_s1, weight_decay=1e-4)
    for _ in range(epochs_s1):
        model.train()
        perm = torch.randperm(N)
        for st in range(0, N, batch_size):
            idx = perm[st:st + batch_size]
            opt1.zero_grad()
            logits, _, _ = model(X_tr_t[idx])
            loss = F.binary_cross_entropy_with_logits(logits, Y_tr_t[idx])
            loss.backward()
            opt1.step()

    model.eval()
    with torch.no_grad():
        smgcn_scores = torch.sigmoid(model(X_ev_t)[0]).numpy()

    # Stage 2: SDPR / CLEPR (Multi-task + SupCon therapeutic-method-aware contrastive learning)
    opt2 = torch.optim.AdamW(model.parameters(), lr=lr_s2, weight_decay=1e-4)
    tau = 0.25
    for _ in range(epochs_s2):
        model.train()
        perm = torch.randperm(N)
        for st in range(0, N, batch_size):
            idx = perm[st:st + batch_size]
            if len(idx) < 4:
                continue
            opt2.zero_grad()
            logits, u_set, i_set = model(X_tr_t[idx], pad_t[idx], mask_t[idx])
            bce = F.binary_cross_entropy_with_logits(logits, Y_tr_t[idx])
            u_n = F.normalize(u_set, p=2, dim=1)
            i_n = F.normalize(i_set, p=2, dim=1)
            cl = torch.matmul(u_n, i_n.t()) / tau
            lbl = pos_t[idx].unsqueeze(1)
            pm = (lbl == lbl.t()).float()
            cl = cl - cl.max(dim=1, keepdim=True)[0].detach()
            lp = cl - torch.log(torch.exp(cl).sum(dim=1, keepdim=True) + 1e-12)
            con = -(pm * lp).sum(dim=1) / pm.sum(dim=1).clamp(min=1.0)
            loss = bce + 0.05 * con.mean()
            loss.backward()
            opt2.step()

    model.eval()
    with torch.no_grad():
        sdpr_scores = torch.sigmoid(model(X_ev_t)[0]).numpy()

    return smgcn_scores, sdpr_scores


class _KDHRNet(nn.Module):
    """KDHR (Knowledge-enhanced Dual-layer Heterogeneous Graph Recommendation, Yang et al. 2022).

    Propagates symptom & herb representations across the bipartite symptom-herb graph plus
    a herb-property/efficacy Knowledge Graph (KG) herb-herb adjacency matrix and symptom-symptom
    co-occurrence graph, concatenating multi-layer GCN representations for prescription scoring.
    """

    def __init__(
        self,
        n_sym: int,
        n_herb: int,
        sh_adj: torch.Tensor,
        ss_adj: torch.Tensor,
        hh_kg_adj: torch.Tensor,
        emb_dim: int = 64,
        hidden: int = 96,
    ):
        super().__init__()
        self.n_sym, self.n_herb = n_sym, n_herb
        self.register_buffer("sh_adj", sh_adj)
        self.register_buffer("ss_adj", ss_adj)
        self.register_buffer("hh_kg_adj", hh_kg_adj)

        self.sym_emb = nn.Parameter(torch.empty(n_sym, emb_dim))
        self.herb_emb = nn.Parameter(torch.empty(n_herb, emb_dim))
        nn.init.xavier_uniform_(self.sym_emb)
        nn.init.xavier_uniform_(self.herb_emb)

        self.gcn1 = nn.Linear(emb_dim, hidden)
        self.gcn2 = nn.Linear(hidden, hidden)
        self.ss_lin = nn.Linear(emb_dim, hidden)
        self.hh_lin = nn.Linear(emb_dim, hidden)
        self.sym_fuse = nn.Sequential(nn.Linear(emb_dim + 2 * hidden, hidden), nn.ReLU(), nn.Dropout(0.15))
        self.herb_fuse = nn.Sequential(nn.Linear(emb_dim + 2 * hidden, hidden), nn.ReLU(), nn.Dropout(0.15))
        self.herb_bias = nn.Parameter(torch.full((n_herb,), -3.0))
        self.logit_scale = nn.Parameter(torch.tensor(3.5))

    def forward(self, sym_multi: torch.Tensor) -> torch.Tensor:
        x0 = torch.cat([self.sym_emb, self.herb_emb], dim=0)
        x1 = F.relu(self.gcn1(torch.sparse.mm(self.sh_adj, x0)))
        x2 = F.relu(self.gcn2(torch.sparse.mm(self.sh_adj, x1)))
        s1, h1 = torch.split(x1, [self.n_sym, self.n_herb], dim=0)
        s2, h2 = torch.split(x2, [self.n_sym, self.n_herb], dim=0)
        s_kg = F.relu(self.ss_lin(torch.sparse.mm(self.ss_adj, self.sym_emb)))
        h_kg = F.relu(self.hh_lin(torch.sparse.mm(self.hh_kg_adj, self.herb_emb)))

        s_repr = self.sym_fuse(torch.cat([self.sym_emb, s1 + s2, s_kg], dim=1))
        h_repr = self.herb_fuse(torch.cat([self.herb_emb, h1 + h2, h_kg], dim=1))
        u_mean = torch.matmul(sym_multi, s_repr) / sym_multi.sum(dim=1, keepdim=True).clamp(min=1.0)
        return self.logit_scale * torch.matmul(F.normalize(u_mean, p=2, dim=1), F.normalize(h_repr, p=2, dim=1).t()) + self.herb_bias


def fit_predict_kdhr(
    train_pairs: list[tuple[list[int], list[int]]],
    eval_pairs: list[tuple[list[int], list[int]]],
    n_sym: int,
    n_herb: int,
    herb_categories: list[str] | None = None,
    *,
    epochs: int = 55,
    batch_size: int = 256,
    sym_pair_min: int = 2,
    herb_pair_min: int = 3,
    seed: int = 42,
) -> np.ndarray:
    """Train & evaluate KDHR (Knowledge-enhanced Dual-layer Heterogeneous Graph Recommendation)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cpu")

    sh_adj, ss_adj, hh_co = _build_sdpr_graphs(train_pairs, n_sym, n_herb, sym_pair_min, herb_pair_min)
    # Build Knowledge-Enhanced Herb-Herb Graph combining co-occurrence + shared TCM efficacy property class
    hh_mat = sp.dok_matrix((n_herb, n_herb), dtype=np.float32)
    co_coo = hh_co.coalesce()
    if co_coo._nnz() > 0:
        for r, c in zip(co_coo.indices()[0].tolist(), co_coo.indices()[1].tolist()):
            hh_mat[r, c] = 1.0
    if herb_categories:
        by_cat: dict[str, list[int]] = collections.defaultdict(list)
        for hi, cat in enumerate(herb_categories):
            if cat:
                by_cat[cat].append(hi)
        for members in by_cat.values():
            # Connect herbs sharing TCM pharmacological efficacy class (bounded weight 0.5)
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    a, b = members[i], members[j]
                    hh_mat[a, b] = max(hh_mat[a, b], 0.5)
                    hh_mat[b, a] = max(hh_mat[b, a], 0.5)
    for i in range(n_herb):
        hh_mat[i, i] = 1.0
    hh_kg_adj = _normalize_adj_tensor(hh_mat)

    def _to_mats(pairs):
        S = np.zeros((len(pairs), n_sym), dtype=np.float32)
        Y = np.zeros((len(pairs), n_herb), dtype=np.float32)
        for i, (ss, hs) in enumerate(pairs):
            if ss:
                S[i, list(set(ss))] = 1.0
            if hs:
                Y[i, list(set(hs))] = 1.0
        return S, Y

    S_tr, Y_tr = _to_mats(train_pairs)
    S_ev, _ = _to_mats(eval_pairs)
    model = _KDHRNet(n_sym, n_herb, sh_adj, ss_adj, hh_kg_adj).to(device)
    with torch.no_grad():
        freq = np.clip(Y_tr.mean(axis=0), 1e-4, 1.0 - 1e-4)
        model.herb_bias.copy_(torch.tensor(np.log(freq / (1.0 - freq)), dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    n_tr = len(train_pairs)
    for _ in range(epochs):
        model.train()
        perm = np.random.permutation(n_tr)
        for st in range(0, n_tr, batch_size):
            idx = perm[st:st + batch_size]
            sb = torch.tensor(S_tr[idx], device=device)
            yb = torch.tensor(Y_tr[idx], device=device)
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(sb), yb)
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        scores = torch.sigmoid(model(torch.tensor(S_ev, device=device))).cpu().numpy()
    return scores


def run_supervised_baselines(
    train_cases: list,
    eval_cases: list,
    kb,
    ptm_symptoms: list[str],
    *,
    top20: set[str] | None = None,
    seed: int = 42,
) -> dict[str, dict]:
    """Run all non-LLM supervised & retrieval baselines on the exact same split."""
    vocab = sorted(kb.lexicon.labels)
    h2i = {h: i for i, h in enumerate(vocab)}
    H = len(vocab)
    tr_texts = [c.text for c in train_cases]
    ev_texts = [c.text for c in eval_cases]

    Y_tr = np.zeros((len(train_cases), H), dtype=np.float32)
    for i, c in enumerate(train_cases):
        for h in set(c.herbs):
            if h in h2i:
                Y_tr[i, h2i[h]] = 1.0

    def _eval_mat(scores: np.ndarray) -> dict:
        per_case = {}
        for i, c in enumerate(eval_cases):
            order = np.argsort(-scores[i])[:10]
            pred = [vocab[int(j)] for j in order]
            per_case[c.cid] = score_prediction(pred, list(c.herbs), kb, top20=top20)
        return {"summary": summarize_metrics(list(per_case.values())), "per_case": per_case}

    results: dict[str, dict] = {}

    # 1. Global Frequency
    freq_vec = Y_tr.mean(axis=0)
    results["Global_Freq"] = _eval_mat(np.tile(freq_vec, (len(eval_cases), 1)))

    # 2. Char TF-IDF kNN (k=25)
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True, min_df=2, max_features=20000)
    X_tr = vec.fit_transform(tr_texts)
    X_ev = vec.transform(ev_texts)
    sims = (X_ev @ X_tr.T).toarray()
    k = min(25, len(train_cases))
    knn_scores = np.zeros((len(eval_cases), H), dtype=np.float32)
    for i in range(len(eval_cases)):
        top_idx = np.argpartition(-sims[i], k - 1)[:k]
        w = np.maximum(sims[i, top_idx], 0.0)
        if w.sum() > 0:
            knn_scores[i] = (w[:, None] * Y_tr[top_idx]).sum(axis=0) / w.sum()
        else:
            knn_scores[i] = freq_vec
    results["CharTFIDF_kNN25"] = _eval_mat(knn_scores)

    # 3. Char TF-IDF Ridge (multi-label)
    ridge = Ridge(alpha=3.0, random_state=seed)
    ridge.fit(X_tr, Y_tr)
    results["TFIDF_Ridge"] = _eval_mat(ridge.predict(X_ev))

    # 4. Char TF-IDF Logistic Regression (per active herb)
    lr_scores = np.tile(freq_vec * 0.01, (len(eval_cases), 1)).astype(np.float32)
    active_h = np.where(Y_tr.sum(axis=0) >= 3)[0]
    for hi in active_h:
        y_col = Y_tr[:, hi].astype(int)
        if y_col.sum() == len(y_col):
            lr_scores[:, hi] = 1.0
            continue
        clf = LogisticRegression(C=2.0, max_iter=300, solver="liblinear")
        clf.fit(X_tr, y_col)
        lr_scores[:, hi] = clf.predict_proba(X_ev)[:, 1]
    results["TFIDF_LR"] = _eval_mat(lr_scores)

    # 5. Text-Enhanced Neural Multi-Label MLP (strong neural baseline using full free-text!)
    torch.manual_seed(seed)
    X_tr_d = torch.tensor(X_tr.toarray(), dtype=torch.float32)
    X_ev_d = torch.tensor(X_ev.toarray(), dtype=torch.float32)
    Y_tr_t = torch.tensor(Y_tr, dtype=torch.float32)
    mlp = nn.Sequential(
        nn.Linear(X_tr_d.shape[1], 256),
        nn.ReLU(),
        nn.Dropout(0.30),
        nn.Linear(256, H),
    )
    opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=1e-2)
    for _ in range(35):
        mlp.train()
        perm = torch.randperm(len(train_cases))
        for st in range(0, len(train_cases), 128):
            idx = perm[st:st + 128]
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(mlp(X_tr_d[idx]), Y_tr_t[idx])
            loss.backward()
            opt.step()
    mlp.eval()
    with torch.no_grad():
        mlp_scores = torch.sigmoid(mlp(X_ev_d)).numpy()
    results["Text_NeuralMLP"] = _eval_mat(mlp_scores)

    # 6. SMGCN & SDPR (CLEPR, IEEE JBHI 2025) on PTM symptoms
    n_sym = len(ptm_symptoms) + 1
    def _enc_sym(cs):
        pairs = []
        for c in cs:
            sids = [i for i, s in enumerate(ptm_symptoms) if s in c.text] or [len(ptm_symptoms)]
            hids = [h2i[h] for h in c.herbs if h in h2i]
            pairs.append((sids, hids))
        return pairs

    smgcn_s, sdpr_s = fit_predict_smgcn_sdpr(
        _enc_sym(train_cases), _enc_sym(eval_cases), n_sym, H,
        epochs_s1=50, epochs_s2=25, batch_size=min(256, max(64, len(train_cases) // 4)),
        sym_pair_min=2, herb_pair_min=3 if len(train_cases) <= 600 else 8, seed=seed,
    )
    results["SMGCN"] = _eval_mat(smgcn_s)
    results["SDPR"] = _eval_mat(sdpr_s)

    # 7. KDHR (Knowledge-enhanced Dual-layer Heterogeneous Graph Recommendation, Yang et al. 2022)
    herb_cats = [kb.categories.get(h, "") if hasattr(kb, "categories") else "" for h in vocab]
    kdhr_s = fit_predict_kdhr(
        _enc_sym(train_cases), _enc_sym(eval_cases), n_sym, H, herb_cats,
        epochs=55, batch_size=min(256, max(64, len(train_cases) // 4)),
        sym_pair_min=2, herb_pair_min=3 if len(train_cases) <= 600 else 8, seed=seed,
    )
    results["KDHR"] = _eval_mat(kdhr_s)

    return results


# ============================================================================
# 2. Fair LLM Agent & Self-Evolving Memory Baselines (Same Model, Clean Prompt)
# ============================================================================

def _parse_baseline_herbs(resp, kb, max_herbs: int = 20) -> list[str]:
    if not resp.ok or not isinstance(resp.data, dict):
        return []
    raw = resp.data.get("herbs")
    if not isinstance(raw, list):
        return []
    herbs, _ = kb.lexicon.normalize_list([str(h) for h in raw if isinstance(h, str)])
    return herbs[:max_herbs]


def run_llm_agent_baselines(
    train_cases: list,
    eval_cases: list,
    kb,
    llm,
    out_root: str | Path,
    *,
    methods: list[str] = ("S0_clean", "Case_RAG", "KG_RAG", "Dynamic_Cheatsheet", "ACE_Playbook", "ReasoningBank"),
    workers: int = 4,
    top20: set[str] | None = None,
    verbose: bool = True,
) -> dict[str, dict]:
    """Run clean, faithful same-model LLM baselines (no-skill, RAG, DC, ACE, ReasoningBank)."""
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    is_mock = hasattr(llm, "calls")
    if is_mock:
        install_mock_handlers(llm)
    vocab_text = None if is_mock else "、".join(kb.lexicon.labels)
    eff_w = 1 if is_mock else max(1, int(workers))

    # Build train TF-IDF index for Case-RAG & ReasoningBank retrieval (strictly train_cases!)
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True, min_df=1)
    tr_mat = vec.fit_transform([c.text for c in train_cases]) if train_cases else None

    def retrieve_cases(text: str, k: int = 5) -> list[dict]:
        if tr_mat is None:
            return []
        sims = (tr_mat @ vec.transform([text]).T).toarray().ravel()
        top_idx = np.argsort(-sims)[:k]
        return [
            {"text": train_cases[int(i)].text[:120], "herbs": list(train_cases[int(i)].herbs)[:10]}
            for i in top_idx if sims[i] > 0.05
        ]

    def eval_single_arm(name: str, payload_builder) -> dict:
        arm_dir = out_root / name
        ro_dir = arm_dir / "rollouts"
        ro_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()

        def run_one(case):
            rpath = ro_dir / f"{case.cid}.json"
            if rpath.exists():
                saved = read_json(rpath)
                if saved.get("case") == case.public():
                    return saved
            payload = payload_builder(case)
            if is_mock:
                payload["vocabulary"] = kb.lexicon.labels
            req = prompts.build_baseline_messages(payload, vocab_text)
            tkey = getattr(case, "text_key", "") or text_key(case.text)
            resp = llm.chat_json(req, temperature=0.0, sample_key=f"{tkey[:16]}:base:{name}", task="baseline_prescribe")
            herbs = _parse_baseline_herbs(resp, kb)
            ro = {"case": case.public(), "method": name, "herbs": herbs, "raw": resp.data if resp.ok else {}}
            save_json(rpath, ro)
            return ro

        if eff_w > 1 and len(eval_cases) > 1:
            with ThreadPoolExecutor(max_workers=eff_w) as pool:
                rollouts = list(pool.map(run_one, eval_cases))
        else:
            rollouts = [run_one(c) for c in eval_cases]

        per_case = {}
        for case, ro in zip(eval_cases, rollouts):
            per_case[case.cid] = score_prediction(ro["herbs"], list(case.herbs), kb, top20=top20)
        summ = summarize_metrics(list(per_case.values()))
        save_json(arm_dir / "results.json", {"method": name, "summary": summ, "per_case": per_case})
        if verbose:
            print(f"[baseline:{name:20s}] P@5={summ['p@5']*100:.2f}% R@5={summ['r@5']*100:.2f}% F1@5={summ['f1@5']*100:.2f}% Tail={summ['tail_p@5']*100:.2f}% ({time.monotonic()-t0:.1f}s)", flush=True)
        return {"summary": summ, "per_case": per_case}

    # Helper: generate/cache clean S0 predictions on a subsample of train cases for memory-evolving baselines
    def get_train_s0(sample_cases: list) -> dict[str, list[str]]:
        s0_dir = out_root / "_train_s0"
        s0_dir.mkdir(parents=True, exist_ok=True)

        def run_tr(case):
            rp = s0_dir / f"{case.cid}.json"
            if rp.exists():
                return case.cid, read_json(rp)["herbs"]
            payload: dict = {"case_text": case.text}
            if is_mock:
                payload["vocabulary"] = kb.lexicon.labels
            req = prompts.build_baseline_messages(payload, vocab_text)
            tkey = getattr(case, "text_key", "") or text_key(case.text)
            resp = llm.chat_json(req, temperature=0.0, sample_key=f"{tkey[:16]}:base:S0_clean", task="baseline_prescribe")
            herbs = _parse_baseline_herbs(resp, kb)
            save_json(rp, {"cid": case.cid, "herbs": herbs})
            return case.cid, herbs

        if eff_w > 1 and len(sample_cases) > 1:
            with ThreadPoolExecutor(max_workers=eff_w) as pool:
                return dict(pool.map(run_tr, sample_cases))
        return dict(run_tr(c) for c in sample_cases)

    out: dict[str, dict] = {}
    for m in methods:
        if m == "S0_clean":
            out[m] = eval_single_arm(m, lambda c: {"case_text": c.text})
        elif m == "Case_RAG":
            out[m] = eval_single_arm(m, lambda c: {"case_text": c.text, "cases": retrieve_cases(c.text, k=5)})
        elif m == "KG_RAG":
            def _kg_pl(c):
                ctx = kb.kg_context(c.text) if hasattr(kb, "kg_context") else {}
                return {"case_text": c.text, "knowledge": ctx}
            out[m] = eval_single_arm(m, _kg_pl)
        elif m == "Dynamic_Cheatsheet":
            mem_file = out_root / m / "cheatsheet.json"
            if mem_file.exists():
                cs_text = read_json(mem_file)["cheatsheet"]
            else:
                sample = train_cases[: min(200, len(train_cases))]
                s0_tr = get_train_s0(sample)
                cs_text = ""
                for st in range(0, len(sample), 25):
                    batch = sample[st:st + 25]
                    examples = [
                        {"text": c.text[:120], "pred": s0_tr[c.cid][:8], "gold": list(c.herbs)[:10]}
                        for c in batch[:10]
                    ]
                    resp = llm.chat_json(
                        prompts.build_json_messages(prompts.DC_UPDATE_PROMPT, {"current_cheatsheet": cs_text, "cases": examples}),
                        temperature=0.0, sample_key=f"dc_update:{st}", task="dc_update",
                    )
                    if resp.ok and isinstance(resp.data.get("cheatsheet"), str) and resp.data["cheatsheet"].strip():
                        cs_text = resp.data["cheatsheet"].strip()[:2000]
                save_json(mem_file, {"cheatsheet": cs_text})
            out[m] = eval_single_arm(m, lambda c, _cs=cs_text: {"case_text": c.text, "cheatsheet": _cs})
        elif m == "ACE_Playbook":
            mem_file = out_root / m / "playbook.json"
            if mem_file.exists():
                pb = read_json(mem_file)["playbook"]
            else:
                sample = train_cases[: min(200, len(train_cases))]
                s0_tr = get_train_s0(sample)
                pb: list[dict] = []
                nid = 1
                for st in range(0, len(sample), 25):
                    batch = sample[st:st + 25]
                    examples = [
                        {"text": c.text[:120], "pred": s0_tr[c.cid][:8], "gold": list(c.herbs)[:10]}
                        for c in batch[:10]
                    ]
                    resp = llm.chat_json(
                        prompts.build_json_messages(prompts.ACE_CURATE_PROMPT, {"playbook": pb, "cases": examples}),
                        temperature=0.0, sample_key=f"ace_curate:{st}", task="ace_curate",
                    )
                    if resp.ok and isinstance(resp.data.get("ops"), list):
                        for op in resp.data["ops"][:5]:
                            if not isinstance(op, dict):
                                continue
                            kind = str(op.get("op", "")).lower()
                            txt = str(op.get("text", "")).strip()[:90]
                            if kind == "delete":
                                pb = [x for x in pb if x["id"] != op.get("id")]
                            elif kind == "edit" and txt:
                                for x in pb:
                                    if x["id"] == op.get("id"):
                                        x["text"] = txt
                            elif kind == "add" and txt and len(pb) < 15:
                                pb.append({"id": f"A{nid:02d}", "text": txt})
                                nid += 1
                save_json(mem_file, {"playbook": pb})
            out[m] = eval_single_arm(m, lambda c, _pb=pb: {"case_text": c.text, "playbook": [x["text"] for x in _pb]})
        elif m == "ReasoningBank":
            mem_file = out_root / m / "bank.json"
            if mem_file.exists():
                bank = read_json(mem_file)["bank"]
            else:
                sample = train_cases[: min(160, len(train_cases))]
                s0_tr = get_train_s0(sample)
                bank = []

                def extract_one(c):
                    pred = s0_tr[c.cid]
                    p5 = len(set(pred[:5]) & set(c.herbs)) / 5.0
                    outcome = "success" if p5 >= 0.4 else "failure"
                    pl = {"text": c.text[:140], "pred": pred[:8], "gold": list(c.herbs)[:10], "outcome": outcome}
                    resp = llm.chat_json(
                        prompts.build_json_messages(prompts.REASONINGBANK_EXTRACT_PROMPT, pl),
                        temperature=0.0, sample_key=f"rb_ext:{c.cid}", task="rb_extract",
                    )
                    if resp.ok and isinstance(resp.data, dict) and str(resp.data.get("strategy", "")).strip():
                        return {
                            "cid": c.cid,
                            "text": c.text[:140],
                            "outcome": outcome,
                            "title": str(resp.data.get("title", ""))[:30],
                            "description": str(resp.data.get("description", ""))[:60],
                            "strategy": str(resp.data.get("strategy", ""))[:160],
                        }
                    return None

                if eff_w > 1 and len(sample) > 1:
                    with ThreadPoolExecutor(max_workers=eff_w) as pool:
                        items = list(pool.map(extract_one, sample))
                else:
                    items = [extract_one(c) for c in sample]
                bank = [x for x in items if x is not None]
                save_json(mem_file, {"bank": bank})

            if bank:
                b_vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True, min_df=1)
                b_mat = b_vec.fit_transform([f"{x['text']} {x['description']} {x['title']}" for x in bank])
            else:
                b_vec, b_mat = None, None

            def _rb_pl(c):
                if b_mat is None:
                    return {"case_text": c.text}
                sims = (b_mat @ b_vec.transform([c.text]).T).toarray().ravel()
                top_idx = np.argsort(-sims)[:4]
                strats = [
                    {"title": bank[int(i)]["title"], "strategy": bank[int(i)]["strategy"]}
                    for i in top_idx if sims[i] > 0.05
                ]
                return {"case_text": c.text, "strategies": strats} if strats else {"case_text": c.text}

            out[m] = eval_single_arm(m, _rb_pl)
        elif m == "Reflexion":
            # Shinn et al. (NeurIPS 2023): episodic verbal self-reflection on failure cases
            mem_file = out_root / m / "reflections.json"
            if mem_file.exists():
                refl_bank = read_json(mem_file)["reflections"]
            else:
                sample = train_cases[: min(160, len(train_cases))]
                s0_tr = get_train_s0(sample)
                failures = [c for c in sample if (len(set(s0_tr[c.cid][:5]) & set(c.herbs)) / 5.0) < 0.4]

                def reflect_one(c):
                    pl = {"text": c.text[:140], "pred": s0_tr[c.cid][:8], "gold": list(c.herbs)[:10]}
                    resp = llm.chat_json(
                        prompts.build_json_messages(prompts.REFLEXION_PROMPT, pl),
                        temperature=0.0, sample_key=f"reflexion:{c.cid}", task="reflexion",
                    )
                    if resp.ok and isinstance(resp.data, dict) and str(resp.data.get("reflection", "")).strip():
                        return {"cid": c.cid, "text": c.text[:140], "reflection": str(resp.data["reflection"]).strip()[:140]}
                    return None

                if eff_w > 1 and len(failures) > 1:
                    with ThreadPoolExecutor(max_workers=eff_w) as pool:
                        items = list(pool.map(reflect_one, failures))
                else:
                    items = [reflect_one(c) for c in failures]
                refl_bank = [x for x in items if x is not None]
                save_json(mem_file, {"reflections": refl_bank})

            if refl_bank:
                r_vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True, min_df=1)
                r_mat = r_vec.fit_transform([f"{x['text']} {x['reflection']}" for x in refl_bank])
            else:
                r_vec, r_mat = None, None

            def _refl_pl(c):
                if r_mat is None:
                    return {"case_text": c.text}
                sims = (r_mat @ r_vec.transform([c.text]).T).toarray().ravel()
                top_idx = np.argsort(-sims)[:4]
                rules = [refl_bank[int(i)]["reflection"] for i in top_idx if sims[i] > 0.05]
                return {"case_text": c.text, "rules": rules} if rules else {"case_text": c.text}

            out[m] = eval_single_arm(m, _refl_pl)
        elif m == "ExpeL":
            # Zhao et al. (AAAI 2024): extracted contrastive insights + top-3 successful trajectories
            mem_file = out_root / m / "expel.json"
            if mem_file.exists():
                expel_obj = read_json(mem_file)
                insights = expel_obj["insights"]
                succ_cases = expel_obj["successes"]
            else:
                sample = train_cases[: min(200, len(train_cases))]
                s0_tr = get_train_s0(sample)
                insights: list[str] = []
                for st in range(0, len(sample), 25):
                    batch = sample[st:st + 25]
                    examples = [
                        {
                            "text": c.text[:120],
                            "pred": s0_tr[c.cid][:8],
                            "gold": list(c.herbs)[:10],
                            "outcome": "success" if (len(set(s0_tr[c.cid][:5]) & set(c.herbs)) / 5.0) >= 0.4 else "failure",
                        }
                        for c in batch[:10]
                    ]
                    resp = llm.chat_json(
                        prompts.build_json_messages(prompts.EXPEL_INSIGHT_PROMPT, {"insights": insights, "cases": examples}),
                        temperature=0.0, sample_key=f"expel_ins:{st}", task="expel_insight",
                    )
                    if resp.ok and isinstance(resp.data.get("ops"), list):
                        for op in resp.data["ops"][:4]:
                            if not isinstance(op, dict):
                                continue
                            kind = str(op.get("op", "")).upper()
                            txt = str(op.get("text", "")).strip()[:80]
                            idx = int(op.get("idx", 0)) if str(op.get("idx", "")).isdigit() else -1
                            if kind == "DELETE" and 0 <= idx < len(insights):
                                insights.pop(idx)
                            elif kind == "EDIT" and txt and 0 <= idx < len(insights):
                                insights[idx] = txt
                            elif kind == "ADD" and txt and len(insights) < 12 and txt not in insights:
                                insights.append(txt)
                succ_cases = [
                    {"cid": c.cid, "text": c.text[:120], "herbs": list(c.herbs)[:10]}
                    for c in sample
                    if (len(set(s0_tr[c.cid][:5]) & set(c.herbs)) / 5.0) >= 0.4
                ]
                save_json(mem_file, {"insights": insights, "successes": succ_cases})

            if succ_cases:
                ex_vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True, min_df=1)
                ex_mat = ex_vec.fit_transform([x["text"] for x in succ_cases])
            else:
                ex_vec, ex_mat = None, None

            def _expel_pl(c):
                pl: dict = {"case_text": c.text}
                if insights:
                    pl["rules"] = insights[:10]
                if ex_mat is not None:
                    sims = (ex_mat @ ex_vec.transform([c.text]).T).toarray().ravel()
                    top_idx = np.argsort(-sims)[:3]
                    ex_cs = [{"text": succ_cases[int(i)]["text"], "herbs": succ_cases[int(i)]["herbs"]} for i in top_idx if sims[i] > 0.05]
                    if ex_cs:
                        pl["cases"] = ex_cs
                return pl

            out[m] = eval_single_arm(m, _expel_pl)
        elif m == "MemRL":
            # MemRL (2026): Two-Phase Retrieval (semantic top-15 -> Q-value utility rerank top-4)
            # Q-values learned strictly on revealed train_cases via LOO utility TD update!
            mem_file = out_root / m / "memrl_q.json"
            if mem_file.exists():
                q_vals = np.array(read_json(mem_file)["q_values"], dtype=np.float64)
            else:
                n_tr = len(train_cases)
                q_vals = np.full(n_tr, 0.30, dtype=np.float64)
                if tr_mat is not None and n_tr >= 2:
                    sim_tr = (tr_mat @ tr_mat.T).toarray()
                    np.fill_diagonal(sim_tr, -1.0)
                    gold_sets = [set(c.herbs) for c in train_cases]
                    # 3 TD passes: reward of memory j when retrieved for neighbor i is precision@5 overlap with gold_i
                    for _ in range(3):
                        for i in range(n_tr):
                            top_nb = np.argsort(-sim_tr[i])[:8]
                            for j in top_nb:
                                if sim_tr[i, j] <= 0.08:
                                    continue
                                r_ij = len(set(train_cases[int(j)].herbs[:5]) & gold_sets[i]) / 5.0
                                q_vals[int(j)] += 0.15 * (r_ij - q_vals[int(j)])
                save_json(mem_file, {"q_values": [round(float(x), 4) for x in q_vals]})

            def _memrl_pl(c):
                if tr_mat is None or len(q_vals) != len(train_cases):
                    return {"case_text": c.text}
                sims = (tr_mat @ vec.transform([c.text]).T).toarray().ravel()
                # Phase 1: semantic candidate pool (top-15)
                cand_idx = [int(i) for i in np.argsort(-sims)[:15] if sims[i] > 0.05]
                if not cand_idx:
                    return {"case_text": c.text}
                # Phase 2: utility-weighted reranking (0.5 * sim + 0.5 * Q)
                s_arr = np.array([sims[i] for i in cand_idx], dtype=np.float64)
                q_arr = np.array([q_vals[i] for i in cand_idx], dtype=np.float64)
                s_norm = (s_arr - s_arr.min()) / max(1e-6, s_arr.max() - s_arr.min())
                q_norm = (q_arr - q_arr.min()) / max(1e-6, q_arr.max() - q_arr.min())
                comb = 0.5 * s_norm + 0.5 * q_norm
                best = [cand_idx[int(k)] for k in np.argsort(-comb)[:5]]
                return {
                    "case_text": c.text,
                    "cases": [
                        {"text": train_cases[i].text[:120], "herbs": list(train_cases[i].herbs)[:10], "utility_q": round(float(q_vals[i]), 3)}
                        for i in best
                    ],
                }

            out[m] = eval_single_arm(m, _memrl_pl)
        elif m == "Self_Consistency_2Call":
            # Wang et al. (ICLR 2023) Self-Consistency @ 2-Call Budget:
            # Exact 2-Call compute-matched baseline (T=0.0 greedy + T=0.7 stochastic sample -> Reciprocal Rank Fusion).
            arm_dir = out_root / m
            ro_dir = arm_dir / "rollouts"
            ro_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.monotonic()

            def run_sc2(case):
                rpath = ro_dir / f"{case.cid}.json"
                if rpath.exists():
                    saved = read_json(rpath)
                    if saved.get("case") == case.public():
                        return saved
                tkey = getattr(case, "text_key", "") or text_key(case.text)
                pl1: dict = {"case_text": case.text}
                pl2: dict = {"case_text": case.text, "perspective": "请从鉴别证候与代表方骨另一视角独立核验遣药"}
                if is_mock:
                    pl1["vocabulary"] = kb.lexicon.labels
                    pl2["vocabulary"] = kb.lexicon.labels
                r1 = llm.chat_json(prompts.build_baseline_messages(pl1, vocab_text), temperature=0.0, sample_key=f"{tkey[:16]}:base:S0_clean", task="baseline_prescribe")
                r2 = llm.chat_json(prompts.build_baseline_messages(pl2, vocab_text), temperature=0.7, sample_key=f"{tkey[:16]}:base:SC2_s2", task="baseline_prescribe")
                h1 = _parse_baseline_herbs(r1, kb)
                h2 = _parse_baseline_herbs(r2, kb)
                rrf: dict[str, float] = {}
                for rnk, h in enumerate(h1):
                    rrf[h] = rrf.get(h, 0.0) + 1.0 / (3.0 + rnk)
                for rnk, h in enumerate(h2):
                    rrf[h] = rrf.get(h, 0.0) + 0.92 / (3.0 + rnk)
                merged = [h for h, _ in sorted(rrf.items(), key=lambda kv: (-kv[1], kv[0]))]
                safe_h: list[str] = []
                for h in merged:
                    if not kb.safety.violations(safe_h + [h]):
                        safe_h.append(h)
                        if len(safe_h) >= 12:
                            break
                ro = {"case": case.public(), "method": m, "herbs": safe_h, "sample1": h1, "sample2": h2}
                save_json(rpath, ro)
                return ro

            if eff_w > 1 and len(eval_cases) > 1:
                with ThreadPoolExecutor(max_workers=eff_w) as pool:
                    rollouts = list(pool.map(run_sc2, eval_cases))
            else:
                rollouts = [run_sc2(c) for c in eval_cases]
            per_case = {c.cid: score_prediction(ro["herbs"], list(c.herbs), kb, top20=top20) for c, ro in zip(eval_cases, rollouts)}
            summ = summarize_metrics(list(per_case.values()))
            save_json(arm_dir / "results.json", {"method": m, "summary": summ, "per_case": per_case})
            if verbose:
                print(f"[baseline:{m:20s}] P@5={summ['p@5']*100:.2f}% R@5={summ['r@5']*100:.2f}% F1@5={summ['f1@5']*100:.2f}% ({time.monotonic()-t0:.1f}s)", flush=True)
            out[m] = {"summary": summ, "per_case": per_case}
        elif m == "Case_RAG_2Call":
            # 2-Call Iterative Case-RAG (Draft -> Draft-Expanded Precedent Retrieval -> Refine):
            # Exact 2-Call compute-matched RAG baseline!
            arm_dir = out_root / m
            ro_dir = arm_dir / "rollouts"
            ro_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.monotonic()

            tr_exp_vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True, min_df=1)
            tr_exp_mat = (
                tr_exp_vec.fit_transform([f"{c.text} {' '.join(list(c.herbs)[:8])}" for c in train_cases])
                if train_cases
                else None
            )

            def run_rag2(case):
                rpath = ro_dir / f"{case.cid}.json"
                if rpath.exists():
                    saved = read_json(rpath)
                    if saved.get("case") == case.public():
                        return saved
                tkey = getattr(case, "text_key", "") or text_key(case.text)
                pl1: dict = {"case_text": case.text}
                if is_mock:
                    pl1["vocabulary"] = kb.lexicon.labels
                r1 = llm.chat_json(prompts.build_baseline_messages(pl1, vocab_text), temperature=0.0, sample_key=f"{tkey[:16]}:base:S0_clean", task="baseline_prescribe")
                draft_h = _parse_baseline_herbs(r1, kb)
                rag_cases = []
                if tr_exp_mat is not None:
                    q_txt = f"{case.text} {' '.join(draft_h[:6])}"
                    sims = (tr_exp_mat @ tr_exp_vec.transform([q_txt]).T).toarray().ravel()
                    for ii in np.argsort(-sims)[:5]:
                        if sims[ii] > 0.05:
                            rag_cases.append({"text": train_cases[int(ii)].text[:120], "herbs": list(train_cases[int(ii)].herbs)[:10]})
                pl2: dict = {"case_text": case.text, "initial_draft_herbs": draft_h[:8], "cases": rag_cases}
                if is_mock:
                    pl2["vocabulary"] = kb.lexicon.labels
                r2 = llm.chat_json(prompts.build_baseline_messages(pl2, vocab_text), temperature=0.0, sample_key=f"{tkey[:16]}:base:RAG2_r2", task="baseline_prescribe")
                h2 = _parse_baseline_herbs(r2, kb) or draft_h
                ro = {"case": case.public(), "method": m, "herbs": h2, "draft": draft_h}
                save_json(rpath, ro)
                return ro

            if eff_w > 1 and len(eval_cases) > 1:
                with ThreadPoolExecutor(max_workers=eff_w) as pool:
                    rollouts = list(pool.map(run_rag2, eval_cases))
            else:
                rollouts = [run_rag2(c) for c in eval_cases]
            per_case = {c.cid: score_prediction(ro["herbs"], list(c.herbs), kb, top20=top20) for c, ro in zip(eval_cases, rollouts)}
            summ = summarize_metrics(list(per_case.values()))
            save_json(arm_dir / "results.json", {"method": m, "summary": summ, "per_case": per_case})
            if verbose:
                print(f"[baseline:{m:20s}] P@5={summ['p@5']*100:.2f}% R@5={summ['r@5']*100:.2f}% F1@5={summ['f1@5']*100:.2f}% ({time.monotonic()-t0:.1f}s)", flush=True)
            out[m] = {"summary": summ, "per_case": per_case}

    return out
