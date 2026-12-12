from __future__ import annotations

import hashlib
import math
import os
import pickle
import sys
import threading
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import hstack, lil_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from ..data.dataset import text_key
from ..io import digest

ROBERTA_MODEL = "hfl/chinese-roberta-wwm-ext"
BERT_ZH_MODEL = "bert-base-chinese"
QWEN_MODEL = "Qwen/Qwen3-Embedding-0.6B"


def _local_model_cached(model_name: str) -> bool:
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    slug = f"models--{model_name.replace('/', '--')}"
    return (hub / slug).exists()


def _import_transformers():
    # Bypass unused torchvision when loading text-only HuggingFace encoders.
    if "torchvision" not in sys.modules:
        sys.modules["torchvision"] = None  # type: ignore[assignment]
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    import torch.nn as nn
    from transformers import AutoModel, AutoTokenizer

    return torch, nn, AutoTokenizer, AutoModel


def _select_device(torch):
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _build_encoder_dual(model_name: str, n_herbs: int, n_cats: int):
    torch, nn, _, AutoModel = _import_transformers()

    class TCMEncoderDual(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = AutoModel.from_pretrained(model_name, local_files_only=True)
            d = self.enc.config.hidden_size
            self.norm = nn.LayerNorm(d * 2)
            self.drops = nn.ModuleList([nn.Dropout(p) for p in (0.10, 0.15, 0.20, 0.25, 0.30)])
            self.head_bce = nn.Linear(d * 2, n_herbs)
            self.head_r5 = nn.Linear(d * 2, n_herbs)
            self.head_cat = nn.Linear(d * 2, n_cats)
            nn.init.constant_(self.head_bce.bias, -4.0)

        def encode(self, input_ids, attention_mask):
            out = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            cls = out[:, 0]
            mask = attention_mask.unsqueeze(-1).float()
            mean = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            return self.norm(torch.cat([cls, mean], dim=-1))

        def forward(self, input_ids, attention_mask):
            h = self.encode(input_ids, attention_mask)
            lb = sum(self.head_bce(dp(h)) for dp in self.drops) / len(self.drops)
            lr5 = sum(self.head_r5(dp(h)) for dp in self.drops) / len(self.drops)
            lcat = sum(self.head_cat(dp(h)) for dp in self.drops) / len(self.drops)
            return lb, lr5, lcat

    return TCMEncoderDual()


def _build_qwen_dual(model_name: str, n_herbs: int, n_cats: int, unfreeze_layers: int = 6):
    torch, nn, _, AutoModel = _import_transformers()

    class Qwen3TCMDual(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = AutoModel.from_pretrained(model_name, local_files_only=True, dtype=torch.float32)
            for p in self.enc.parameters():
                p.requires_grad = False
            for layer in self.enc.layers[-unfreeze_layers:]:
                for p in layer.parameters():
                    p.requires_grad = True
            for p in self.enc.norm.parameters():
                p.requires_grad = True
            d = self.enc.config.hidden_size
            self.norm = nn.LayerNorm(d * 2)
            self.drop = nn.Dropout(0.25)
            self.head_bce = nn.Linear(d * 2, n_herbs)
            self.head_r5 = nn.Linear(d * 2, n_herbs)
            self.head_cat = nn.Linear(d * 2, n_cats)
            nn.init.constant_(self.head_bce.bias, -4.0)

        def encode(self, input_ids, attention_mask, last_idx):
            hs = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.float()
            last = hs[torch.arange(hs.size(0), device=hs.device), last_idx]
            mask = attention_mask.unsqueeze(-1).float()
            mean = (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            return self.norm(torch.cat([last, mean], dim=-1))

        def forward(self, input_ids, attention_mask, last_idx):
            h = self.drop(self.encode(input_ids, attention_mask, last_idx))
            return self.head_bce(h), self.head_r5(h), self.head_cat(h)

    return Qwen3TCMDual()


def _compute_hub_mean(mat, k: int = 30, bs: int = 1024, sparse: bool = False) -> np.ndarray:
    """Strictly train-only CSLS local neighborhood mean similarity r_K(y) to suppress generic hubs."""
    n = mat.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.float32)
    kk = min(k, n - 1)
    hub = np.zeros(n, dtype=np.float32)
    for st in range(0, n, bs):
        sim = mat[st:st + bs] @ mat.T
        if sparse:
            sim = sim.toarray().astype(np.float32)
        else:
            sim = np.asarray(sim, dtype=np.float32)
        for r in range(sim.shape[0]):
            sim[r, st + r] = -2.0
        top = np.partition(sim, -kk, axis=1)[:, -kk:]
        hub[st:st + bs] = top.mean(axis=1)
    return hub


class CorpusSkillPrior:
    """Train-only 5-view CSLS hubness-corrected Bayes R@5 skill prior with optional disjoint transfer.

    Strictly forbids val/test data at fit time (including background transfer cases) and masks
    self-matches by cid/text_key. Combines:
      1. Lexical char(1..4) + TCM cue TF-IDF (Ridge + Sparse Linear BCE + CSLS Softmax kNN + pair synergy);
      2. Domain-adapted TCM-RoBERTa dual-head (5x multi-sample dropout, BCE + exact SoftCE R@5 + 30-Cat) + CSLS kNN;
      3. Domain-adapted TCM-BERT-zh (bert-base-chinese) dual-head + CSLS kNN;
      4. Domain-adapted Qwen3-TCM-0.6B dual-head (top-6 layers, float32) + CSLS kNN;
      5. Zero-training frozen pretrained Qwen3-Embedding-0.6B semantic geometry + CSLS kNN;
      6. Joint 5-View CSLS Softmax Kernel kNN + exact Bayes R@5 specificity calibration;
      7. Optional strictly-disjoint General-TCM transfer (domain-boosted lexical + dense CSLS) for disease blocks.
    Never copies raw training prescriptions; exposes only herb/category-level statistical priors.
    """

    def __init__(self) -> None:
        self.fitted: bool = False
        self.herbs: list[str] = []
        self.h2i: dict[str, int] = {}
        self.cats: list[str] = []
        self.vec_char: TfidfVectorizer | None = None
        self.vec_cue: TfidfVectorizer | None = None
        self.X_tr = None
        self.Y_u = None
        self.Y_r = None
        self.Q_r5 = None
        self.herb_inv: np.ndarray | None = None
        self.model_u: Ridge | None = None
        self.model_r: Ridge | None = None
        self.bce_w: np.ndarray | None = None
        self.bce_b: np.ndarray | None = None
        self.pair_cond: np.ndarray | None = None
        self.hub_x: np.ndarray | None = None
        self.train_cids: list[str] = []
        self.train_keys: list[str] = []
        self._cid_set: set[str] = set()
        self._key_set: set[str] = set()
        self.train_hash: str = ""
        # Neural view artifacts (saved separately alongside pickle in <stem>.neural.pt)
        self.has_roberta: bool = False
        self.has_bert: bool = False
        self.has_qwen: bool = False
        self.has_frozen_qwen: bool = False
        self.E_rob_tr: np.ndarray | None = None
        self.E_bert_tr: np.ndarray | None = None
        self.E_qwen_tr: np.ndarray | None = None
        self.E_fq_tr: np.ndarray | None = None
        self.hub_r: np.ndarray | None = None
        self.hub_b: np.ndarray | None = None
        self.hub_q: np.ndarray | None = None
        self.hub_f: np.ndarray | None = None
        # Strictly-disjoint General-TCM background transfer artifacts (disease-block subsets only)
        self.has_bg_transfer: bool = False
        self.bg_n_dom: int = 0
        self.bg_cids: list[str] = []
        self.bg_keys: list[str] = []
        self._bg_cid_set: set[str] = set()
        self._bg_key_set: set[str] = set()
        self.bg_hash: str = ""
        self.bg_vec_char: TfidfVectorizer | None = None
        self.bg_vec_cue: TfidfVectorizer | None = None
        self.bg_X = None
        self.bg_Y_u = None
        self.bg_Q_r5 = None
        self.bg_model_u: Ridge | None = None
        self.bg_model_q: Ridge | None = None
        self.bg_E_rob: np.ndarray | None = None
        self.bg_hub_r: np.ndarray | None = None
        self.bg_E_fq: np.ndarray | None = None
        self.bg_hub_f: np.ndarray | None = None
        self.r5_alpha: float = 0.25
        self.signature: str = ""
        # Runtime-only handles (excluded from pickle)
        self._neural_path: str | None = None
        self._rob_ckpt: dict | None = None
        self._bert_ckpt: dict | None = None
        self._qwen_ckpt: dict | None = None
        self._rob_model = None
        self._rob_tok = None
        self._bert_model = None
        self._bert_tok = None
        self._qwen_model = None
        self._qwen_tok = None
        self._fq_model = None
        self._fq_tok = None
        self._device = None
        self._lock = threading.Lock()

    def __getstate__(self):
        state = self.__dict__.copy()
        for key in (
            "_rob_ckpt", "_bert_ckpt", "_qwen_ckpt",
            "_rob_model", "_rob_tok", "_bert_model", "_bert_tok",
            "_qwen_model", "_qwen_tok", "_fq_model", "_fq_tok",
            "_device", "_lock",
        ):
            state[key] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        for key in (
            "_rob_ckpt", "_bert_ckpt", "_qwen_ckpt",
            "_rob_model", "_rob_tok", "_bert_model", "_bert_tok",
            "_qwen_model", "_qwen_tok", "_fq_model", "_fq_tok",
            "_device",
        ):
            setattr(self, key, None)
        self._lock = threading.Lock()

    def _refresh_signature(self) -> None:
        self.signature = digest({
            "version": 5,
            "n_train": len(self.train_cids),
            "n_herbs": len(self.herbs),
            "has_bce": self.bce_w is not None,
            "has_roberta": self.has_roberta,
            "has_bert": self.has_bert,
            "has_qwen": self.has_qwen,
            "has_frozen_qwen": self.has_frozen_qwen,
            "has_bg_transfer": self.has_bg_transfer,
            "r5_alpha": self.r5_alpha,
            "train_hash": self.train_hash,
            "bg_hash": self.bg_hash,
        })

    def fit(self, train_cases, kb, *, use_neural: bool = True,
            roberta_epochs: int | None = None, bert_epochs: int | None = None,
            qwen_epochs: int | None = None, use_frozen_qwen: bool = True,
            background_cases=()) -> CorpusSkillPrior:
        cases = list(train_cases)
        if any(c.split != "train" for c in cases):
            raise ValueError("CorpusSkillPrior accepts only train cases")
        if len(cases) < 20:
            self.fitted = False
            self.signature = digest({"n_train": len(cases), "fitted": False})
            return self
        hcnt = Counter(h for c in cases for h in set(c.herbs))
        min_h = 3 if len(cases) >= 200 else 2
        self.herbs = [h for h, cnt in sorted(hcnt.items(), key=lambda kv: (-kv[1], kv[0])) if cnt >= min_h]
        if len(self.herbs) < 5:
            self.fitted = False
            self.signature = digest({"n_train": len(cases), "fitted": False})
            return self
        self.h2i = {h: i for i, h in enumerate(self.herbs)}
        self.cats = sorted({cat for h in self.herbs for cat in kb.categories.get(h, ())})
        n, m = len(cases), len(self.herbs)
        self.train_cids = [c.cid for c in cases]
        self.train_keys = [text_key(c.text) for c in cases]
        self._cid_set = set(self.train_cids)
        self._key_set = set(self.train_keys)
        self.train_hash = hashlib.sha256(",".join(sorted(self._cid_set)).encode("utf-8")).hexdigest()

        texts = [c.text for c in cases]
        match_cues = kb.match_cues if hasattr(kb, "match_cues") else kb.match_symptoms
        cue_docs = [" ".join(match_cues(t) + kb.match_symptoms(t)) for t in texts]
        min_df = 2 if n >= 80 else 1
        self.vec_char = TfidfVectorizer(
            analyzer="char", ngram_range=(1, 4), sublinear_tf=True,
            min_df=min_df, max_features=120000,
        )
        self.vec_cue = TfidfVectorizer(token_pattern=r"[^ ]+", sublinear_tf=True, min_df=min_df)
        X_ch = self.vec_char.fit_transform(texts)
        try:
            X_cu = self.vec_cue.fit_transform(cue_docs)
            self.X_tr = hstack([X_ch, 0.45 * X_cu]).tocsr()
        except ValueError:
            self.vec_cue = None
            self.X_tr = X_ch.tocsr()

        Y_u = lil_matrix((n, m), dtype=np.float32)
        Y_r = lil_matrix((n, m), dtype=np.float32)
        Q_r5 = lil_matrix((n, m), dtype=np.float32)
        for i, c in enumerate(cases):
            gs = [h for h in set(c.herbs) if h in self.h2i]
            if not gs:
                continue
            inv06 = 1.0 / (len(gs) ** 0.6)
            inv10 = 1.0 / len(gs)
            for h in gs:
                j = self.h2i[h]
                Y_u[i, j] = 1.0
                Y_r[i, j] = inv06
                Q_r5[i, j] = inv10
        self.Y_u = Y_u.tocsr()
        self.Y_r = Y_r.tocsr()
        self.Q_r5 = Q_r5.tocsr()

        # Strictly train-only Bayes expected-R@5 specificity E_train[1/|G| | h in G].
        y_arr = self.Y_u.toarray().astype(np.float32)
        q_arr = self.Q_r5.toarray().astype(np.float32)
        h_cnt = np.maximum(1.0, y_arr.sum(axis=0))
        gmean = float((q_arr.sum(axis=0) / h_cnt).mean()) if m else 0.15
        self.herb_inv = ((q_arr.sum(axis=0) + 5.0 * gmean) / (h_cnt + 5.0)).astype(np.float32)

        self.model_u = Ridge(alpha=1.8, solver="lsqr", tol=1e-3, fit_intercept=True)
        self.model_u.fit(self.X_tr, y_arr)
        self.model_r = Ridge(alpha=1.8, solver="lsqr", tol=1e-3, fit_intercept=True)
        self.model_r.fit(self.X_tr, self.Y_r.toarray())

        # Optional L2-regularized Linear Multi-Label BCE head for corpora with n >= 1000.
        self.bce_w, self.bce_b = None, None
        if n >= 1000:
            try:
                import torch
                import torch.nn as nn

                torch.manual_seed(42)
                d_in = self.X_tr.shape[1]
                lin = nn.EmbeddingBag(d_in, m, mode="sum", sparse=False)
                bias = nn.Parameter(torch.full((m,), -4.0))
                nn.init.zeros_(lin.weight)
                wd_bce = 1e-2 if n >= 8000 else 1.5e-2
                opt = torch.optim.AdamW(
                    [{"params": [lin.weight], "weight_decay": wd_bce}, {"params": [bias], "weight_decay": 0.0}],
                    lr=0.04,
                )
                epochs = 12 if n >= 8000 else 16
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
                w_row = np.array([1.0 / (max(1, len(set(c.herbs))) ** 0.35) for c in cases], dtype=np.float32)
                rng = np.random.default_rng(42)
                bs = 512 if n >= 8000 else 128
                pos_w = torch.tensor(2.0)
                for _ in range(epochs):
                    perm = rng.permutation(n)
                    for st in range(0, n, bs):
                        bi = perm[st:st + bs]
                        sub = self.X_tr[bi]
                        ind = torch.from_numpy(sub.indices.astype(np.int64))
                        off = torch.from_numpy(sub.indptr[:-1].astype(np.int64))
                        val = torch.from_numpy(sub.data.astype(np.float32))
                        yb = torch.from_numpy(y_arr[bi])
                        wb = torch.from_numpy(w_row[bi])[:, None]
                        logits = lin(ind, off, per_sample_weights=val) + bias
                        loss = (nn.functional.binary_cross_entropy_with_logits(
                            logits, yb, pos_weight=pos_w, reduction="none") * wb).mean()
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    sched.step()
                self.bce_w = lin.weight.detach().cpu().numpy().astype(np.float32)
                self.bce_b = bias.detach().cpu().numpy().astype(np.float32)
            except ImportError:
                self.bce_w, self.bce_b = None, None

        co = (self.Y_u.T @ self.Y_u).toarray().astype(np.float32)
        diag = np.maximum(np.diag(co), 1.0)
        self.pair_cond = co / diag[:, None]
        np.fill_diagonal(self.pair_cond, 0.0)
        self.hub_x = _compute_hub_mean(self.X_tr, k=20, bs=512, sparse=True)

        self.has_roberta = False
        self.has_bert = False
        self.has_qwen = False
        self.has_frozen_qwen = False
        self.E_rob_tr = self.E_bert_tr = self.E_qwen_tr = self.E_fq_tr = None
        self.hub_r = self.hub_b = self.hub_q = self.hub_f = None
        self._rob_ckpt = self._bert_ckpt = self._qwen_ckpt = None
        self.r5_alpha = 0.35

        if use_neural and n >= 200 and self.cats:
            ep_r = (5 if n >= 8000 else 10) if roberta_epochs is None else roberta_epochs
            ep_b = (5 if n >= 8000 else 10) if bert_epochs is None else bert_epochs
            ep_q = (2 if n >= 8000 else 4) if qwen_epochs is None else qwen_epochs
            self._fit_neural_views(cases, kb, y_arr, q_arr,
                                   roberta_epochs=ep_r, bert_epochs=ep_b,
                                   qwen_epochs=ep_q, use_frozen_qwen=use_frozen_qwen)

        bg_list = [c for c in background_cases if c.cid not in self._cid_set and text_key(c.text) not in self._key_set]
        if len(bg_list) >= 10:
            self._fit_background_transfer(cases, bg_list, kb)

        self.fitted = True
        self._refresh_signature()
        return self

    def _train_encoder_dual(self, model_name: str, texts: list[str], y_arr: np.ndarray, q_arr: np.ndarray,
                            y_cat: np.ndarray, w_row: np.ndarray, *, epochs: int, seed: int):
        torch, nn, AutoTokenizer, _ = _import_transformers()
        device = _select_device(torch)
        n, m, n_cats = len(texts), len(self.herbs), len(self.cats)
        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        pad_id = tok.pad_token_id or 0
        seqs = [tok.encode(t, truncation=True, max_length=128) for t in texts]
        torch.manual_seed(seed)
        model = _build_encoder_dual(model_name, m, n_cats).to(device)
        enc_p = list(model.enc.parameters())
        head_p = (list(model.norm.parameters()) + list(model.head_bce.parameters())
                  + list(model.head_r5.parameters()) + list(model.head_cat.parameters()))
        bs = 64 if n >= 8000 else 32
        total_steps = epochs * math.ceil(n / bs)
        warmup = max(1, int(0.08 * total_steps))
        opt = torch.optim.AdamW([
            {"params": enc_p, "lr": 4e-5, "weight_decay": 0.01},
            {"params": head_p, "lr": 8e-4, "weight_decay": 0.01},
        ])

        def _lr_fn(step):
            if step < warmup:
                return float(step + 1) / float(warmup)
            prog = float(step - warmup) / float(max(1, total_steps - warmup))
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)
        pos_w = torch.tensor(2.0, device=device)
        rng = np.random.default_rng(seed)
        for _ in range(epochs):
            model.train()
            order = np.argsort([len(s) + float(rng.uniform(-10, 10)) for s in seqs])
            batches = [order[i:i + bs] for i in range(0, n, bs)]
            rng.shuffle(batches)
            for bi in batches:
                bseqs = [seqs[i] for i in bi]
                ml = max(len(s) for s in bseqs)
                ids = torch.full((len(bseqs), ml), pad_id, dtype=torch.long)
                mask = torch.zeros((len(bseqs), ml), dtype=torch.long)
                for r, s in enumerate(bseqs):
                    ids[r, :len(s)] = torch.tensor(s, dtype=torch.long)
                    mask[r, :len(s)] = 1
                lb, lr5, lcat = model(ids.to(device), mask.to(device))
                yb = torch.from_numpy(y_arr[bi]).to(device)
                qb = torch.from_numpy(q_arr[bi]).to(device)
                wb = torch.from_numpy(w_row[bi])[:, None].to(device)
                cb = torch.from_numpy(y_cat[bi]).to(device)
                loss_bce = (nn.functional.binary_cross_entropy_with_logits(
                    lb, yb, pos_weight=pos_w, reduction="none") * wb).mean()
                loss_r5 = -(qb * torch.log_softmax(lr5, dim=-1)).sum(dim=-1).mean()
                loss_cat = nn.functional.binary_cross_entropy_with_logits(lcat, cb)
                loss = 25.0 * loss_bce + 1.0 * loss_r5 + 0.35 * loss_cat
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
        model.eval()
        ckpt = {
            "model_name": model_name,
            "herbs": list(self.herbs),
            "cats": list(self.cats),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        }
        return model, tok, device, ckpt

    def _fit_neural_views(self, cases, kb, y_arr: np.ndarray, q_arr: np.ndarray, *,
                          roberta_epochs: int = 5, bert_epochs: int = 5,
                          qwen_epochs: int = 2, use_frozen_qwen: bool = True) -> None:
        try:
            torch, nn, AutoTokenizer, AutoModel = _import_transformers()
        except Exception:
            return
        device = _select_device(torch)
        n, m, n_cats = len(cases), len(self.herbs), len(self.cats)
        c2i = {cat: i for i, cat in enumerate(self.cats)}
        y_cat = np.zeros((n, n_cats), dtype=np.float32)
        for i, c in enumerate(cases):
            for h in set(c.herbs):
                for cat in kb.categories.get(h, ()):
                    j = c2i.get(cat)
                    if j is not None:
                        y_cat[i, j] = 1.0
        w_row = np.array([1.0 / (max(1, len(set(c.herbs))) ** 0.35) for c in cases], dtype=np.float32)
        texts = [c.text for c in cases]
        pos_w = torch.tensor(2.0, device=device)

        # View 2: Domain-adapted TCM-RoBERTa Dual-Head
        if roberta_epochs > 0 and _local_model_cached(ROBERTA_MODEL):
            model, tok, device, ckpt = self._train_encoder_dual(
                ROBERTA_MODEL, texts, y_arr, q_arr, y_cat, w_row, epochs=roberta_epochs, seed=42)
            self._rob_model, self._rob_tok, self._device = model, tok, device
            self.E_rob_tr = self._encode_enc_batch(model, tok, texts)
            self.hub_r = _compute_hub_mean(self.E_rob_tr, k=30)
            self._rob_ckpt = ckpt
            self.has_roberta = True

        # View 3: Domain-adapted TCM-BERT-zh (bert-base-chinese) Dual-Head
        if bert_epochs > 0 and _local_model_cached(BERT_ZH_MODEL):
            model, tok, device, ckpt = self._train_encoder_dual(
                BERT_ZH_MODEL, texts, y_arr, q_arr, y_cat, w_row, epochs=bert_epochs, seed=1337)
            self._bert_model, self._bert_tok, self._device = model, tok, device
            self.E_bert_tr = self._encode_enc_batch(model, tok, texts)
            self.hub_b = _compute_hub_mean(self.E_bert_tr, k=30)
            self._bert_ckpt = ckpt
            self.has_bert = True

        # View 4: Domain-adapted Qwen3-TCM-0.6B Dual-Head (top-6 layers, float32)
        if qwen_epochs > 0 and _local_model_cached(QWEN_MODEL):
            tok = AutoTokenizer.from_pretrained(QWEN_MODEL, local_files_only=True)
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token
            eos_id, pad_id = tok.eos_token_id, tok.pad_token_id
            seqs = []
            for t in texts:
                ids = tok.encode(t, truncation=True, max_length=126)
                if eos_id is not None and (not ids or ids[-1] != eos_id):
                    ids = ids + [eos_id]
                seqs.append(ids)
            torch.manual_seed(42)
            unfreeze = 6
            model = _build_qwen_dual(QWEN_MODEL, m, n_cats, unfreeze_layers=unfreeze).to(device)
            enc_p = [p for p in model.enc.parameters() if p.requires_grad]
            head_p = (list(model.norm.parameters()) + list(model.head_bce.parameters())
                      + list(model.head_r5.parameters()) + list(model.head_cat.parameters()))
            bs = 64 if n >= 8000 else 32
            total_steps = qwen_epochs * math.ceil(n / bs)
            warmup = max(1, int(0.08 * total_steps))
            opt = torch.optim.AdamW([
                {"params": enc_p, "lr": 6e-5, "weight_decay": 0.01},
                {"params": head_p, "lr": 1e-3, "weight_decay": 0.01},
            ])

            def _lr_q(step):
                if step < warmup:
                    return float(step + 1) / float(warmup)
                prog = float(step - warmup) / float(max(1, total_steps - warmup))
                return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

            sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_q)
            rng = np.random.default_rng(42)
            for _ in range(qwen_epochs):
                model.train()
                order = np.argsort([len(s) + float(rng.uniform(-10, 10)) for s in seqs])
                batches = [order[i:i + bs] for i in range(0, n, bs)]
                rng.shuffle(batches)
                for bi in batches:
                    bseqs = [seqs[i] for i in bi]
                    ml = max(len(s) for s in bseqs)
                    ids = torch.full((len(bseqs), ml), pad_id, dtype=torch.long)
                    mask = torch.zeros((len(bseqs), ml), dtype=torch.long)
                    lidx = []
                    for r, s in enumerate(bseqs):
                        ids[r, :len(s)] = torch.tensor(s, dtype=torch.long)
                        mask[r, :len(s)] = 1
                        lidx.append(len(s) - 1)
                    lb, lr5, lcat = model(ids.to(device), mask.to(device), torch.tensor(lidx, device=device))
                    yb = torch.from_numpy(y_arr[bi]).to(device)
                    qb = torch.from_numpy(q_arr[bi]).to(device)
                    wb = torch.from_numpy(w_row[bi])[:, None].to(device)
                    cb = torch.from_numpy(y_cat[bi]).to(device)
                    loss_bce = (nn.functional.binary_cross_entropy_with_logits(
                        lb, yb, pos_weight=pos_w, reduction="none") * wb).mean()
                    loss_r5 = -(qb * torch.log_softmax(lr5, dim=-1)).sum(dim=-1).mean()
                    loss_cat = nn.functional.binary_cross_entropy_with_logits(lcat, cb)
                    loss = 25.0 * loss_bce + 1.0 * loss_r5 + 0.35 * loss_cat
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
            model.eval()
            self._qwen_model, self._qwen_tok, self._device = model, tok, device
            self.E_qwen_tr = self._encode_qwen_batch(texts)
            self.hub_q = _compute_hub_mean(self.E_qwen_tr, k=30)
            n_layers = len(model.enc.layers)
            prefixes = ("norm.", "head_bce.", "head_r5.", "head_cat.", "enc.norm.",
                        *(f"enc.layers.{i}." for i in range(n_layers - unfreeze, n_layers)))
            trainable_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()
                            if any(k.startswith(pref) for pref in prefixes)}
            self._qwen_ckpt = {
                "model_name": QWEN_MODEL,
                "unfreeze_layers": unfreeze,
                "herbs": list(self.herbs),
                "cats": list(self.cats),
                "trainable_state_dict": trainable_sd,
            }
            self.has_qwen = True

        # View 5: Zero-training frozen pretrained Qwen3-Embedding-0.6B semantic geometry
        if use_frozen_qwen and _local_model_cached(QWEN_MODEL):
            tok = self._qwen_tok or AutoTokenizer.from_pretrained(QWEN_MODEL, local_files_only=True)
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token
            fq_enc = AutoModel.from_pretrained(QWEN_MODEL, local_files_only=True, dtype=torch.float32).to(device).eval()
            self._fq_model, self._fq_tok, self._device = fq_enc, tok, device
            self.E_fq_tr = self._encode_frozen_qwen_batch(texts)
            self.hub_f = _compute_hub_mean(self.E_fq_tr, k=30)
            self.has_frozen_qwen = True

        if self.has_roberta or self.has_bert or self.has_qwen or self.has_frozen_qwen:
            self.r5_alpha = 0.25

    def _fit_background_transfer(self, dom_cases, bg_cases, kb) -> None:
        """Fit strictly-disjoint General-TCM background transfer (lexical + dense CSLS) for disease blocks."""
        comb = list(dom_cases) + list(bg_cases)
        self.bg_n_dom = len(dom_cases)
        self.bg_cids = [c.cid for c in bg_cases]
        self.bg_keys = [text_key(c.text) for c in bg_cases]
        self._bg_cid_set = set(self.bg_cids)
        self._bg_key_set = set(self.bg_keys)
        self.bg_hash = hashlib.sha256(",".join(sorted(self._bg_cid_set)).encode("utf-8")).hexdigest()

        n_tot, m = len(comb), len(self.herbs)
        texts = [c.text for c in comb]
        match_cues = kb.match_cues if hasattr(kb, "match_cues") else kb.match_symptoms
        cue_docs = [" ".join(match_cues(t) + kb.match_symptoms(t)) for t in texts]
        min_df = 2 if n_tot >= 80 else 1
        self.bg_vec_char = TfidfVectorizer(
            analyzer="char", ngram_range=(1, 4), sublinear_tf=True,
            min_df=min_df, max_features=120000,
        )
        self.bg_vec_cue = TfidfVectorizer(token_pattern=r"[^ ]+", sublinear_tf=True, min_df=min_df)
        X_ch = self.bg_vec_char.fit_transform(texts)
        try:
            X_cu = self.bg_vec_cue.fit_transform(cue_docs)
            self.bg_X = hstack([X_ch, 0.45 * X_cu]).tocsr()
        except ValueError:
            self.bg_vec_cue = None
            self.bg_X = X_ch.tocsr()

        Y_u = lil_matrix((n_tot, m), dtype=np.float32)
        Q_r5 = lil_matrix((n_tot, m), dtype=np.float32)
        for i, c in enumerate(comb):
            gs = [h for h in set(c.herbs) if h in self.h2i]
            if not gs:
                continue
            inv = 1.0 / len(gs)
            for h in gs:
                j = self.h2i[h]
                Y_u[i, j] = 1.0
                Q_r5[i, j] = inv
        self.bg_Y_u = Y_u.tocsr()
        self.bg_Q_r5 = Q_r5.tocsr()

        sw = np.ones(n_tot, dtype=np.float32)
        sw[:self.bg_n_dom] = 3.0
        self.bg_model_u = Ridge(alpha=2.0, solver="lsqr", tol=1e-3, fit_intercept=True)
        self.bg_model_u.fit(self.bg_X, self.bg_Y_u.toarray(), sample_weight=sw)
        self.bg_model_q = Ridge(alpha=2.0, solver="lsqr", tol=1e-3, fit_intercept=True)
        self.bg_model_q.fit(self.bg_X, self.bg_Q_r5.toarray(), sample_weight=sw)

        # Zero-leakage dense transfer using ONLY train-only RoBERTa and frozen pretrained Qwen3!
        self.bg_E_rob = self.bg_hub_r = None
        self.bg_E_fq = self.bg_hub_f = None
        bg_texts = [c.text for c in bg_cases]
        if self.has_roberta and self._rob_model is not None and self.E_rob_tr is not None:
            e_bg_r = self._encode_enc_batch(self._rob_model, self._rob_tok, bg_texts)
            full_r = np.vstack([self.E_rob_tr, e_bg_r])
            self.bg_E_rob = e_bg_r
            self.bg_hub_r = _compute_hub_mean(full_r, k=30)
        if self.has_frozen_qwen and self._fq_model is not None and self.E_fq_tr is not None:
            e_bg_f = self._encode_frozen_qwen_batch(bg_texts)
            full_f = np.vstack([self.E_fq_tr, e_bg_f])
            self.bg_E_fq = e_bg_f
            self.bg_hub_f = _compute_hub_mean(full_f, k=30)
        self.has_bg_transfer = True

    def attach_neural_checkpoints(self, train_cases, kb=None, *,
                                  roberta_pt: str | Path | None = None,
                                  bert_pt: str | Path | None = None,
                                  qwen_pt: str | Path | None = None,
                                  use_frozen_qwen: bool = True,
                                  background_cases=()) -> CorpusSkillPrior:
        """Attach pre-trained strictly-train-only dual-head checkpoints matching this exact train split."""
        cases = list(train_cases)
        if any(c.split != "train" for c in cases):
            raise ValueError("attach_neural_checkpoints accepts only train cases")
        if [c.cid for c in cases] != self.train_cids:
            raise ValueError("train_cases do not match fitted CorpusSkillPrior train split")
        torch, _, AutoTokenizer, AutoModel = _import_transformers()
        device = _select_device(torch)
        self._device = device
        texts = [c.text for c in cases]

        def _align_herb_sd(sd: dict, ckpt_herbs: list[str]) -> dict:
            if list(ckpt_herbs) == self.herbs:
                return {k: v.cpu() for k, v in sd.items()}
            if set(ckpt_herbs) != set(self.herbs):
                raise ValueError("Checkpoint herb vocabulary mismatch")
            c_h2i = {h: i for i, h in enumerate(ckpt_herbs)}
            idx = torch.tensor([c_h2i[h] for h in self.herbs], dtype=torch.long)
            aligned = {}
            for k, v in sd.items():
                t = v.cpu()
                if k in ("head_bce.weight", "head_bce.bias", "head_r5.weight", "head_r5.bias"):
                    t = t.index_select(0, idx)
                aligned[k] = t
            return aligned

        if roberta_pt is not None and Path(roberta_pt).exists():
            ckpt = torch.load(roberta_pt, map_location="cpu", weights_only=False)
            sd = _align_herb_sd(ckpt["state_dict"], ckpt["herbs"])
            self.cats = list(ckpt["cats"])
            model = _build_encoder_dual(ckpt["model_name"], len(self.herbs), len(self.cats))
            model.load_state_dict(sd)
            model.to(device).eval()
            tok = AutoTokenizer.from_pretrained(ckpt["model_name"], local_files_only=True)
            self._rob_model, self._rob_tok = model, tok
            self._rob_ckpt = {
                "model_name": ckpt["model_name"],
                "herbs": list(self.herbs),
                "cats": list(self.cats),
                "state_dict": sd,
            }
            self.E_rob_tr = self._encode_enc_batch(model, tok, texts)
            self.hub_r = _compute_hub_mean(self.E_rob_tr, k=30)
            self.has_roberta = True

        if bert_pt is not None and Path(bert_pt).exists():
            ckpt = torch.load(bert_pt, map_location="cpu", weights_only=False)
            sd = _align_herb_sd(ckpt["state_dict"], ckpt["herbs"])
            self.cats = list(ckpt["cats"])
            model = _build_encoder_dual(ckpt["model_name"], len(self.herbs), len(self.cats))
            model.load_state_dict(sd)
            model.to(device).eval()
            tok = AutoTokenizer.from_pretrained(ckpt["model_name"], local_files_only=True)
            self._bert_model, self._bert_tok = model, tok
            self._bert_ckpt = {
                "model_name": ckpt["model_name"],
                "herbs": list(self.herbs),
                "cats": list(self.cats),
                "state_dict": sd,
            }
            self.E_bert_tr = self._encode_enc_batch(model, tok, texts)
            self.hub_b = _compute_hub_mean(self.E_bert_tr, k=30)
            self.has_bert = True

        if qwen_pt is not None and Path(qwen_pt).exists():
            ckpt = torch.load(qwen_pt, map_location="cpu", weights_only=False)
            tsd = _align_herb_sd(ckpt["trainable_state_dict"], ckpt["herbs"])
            self.cats = list(ckpt["cats"])
            unfreeze = int(ckpt.get("unfreeze_layers", 6))
            model = _build_qwen_dual(ckpt["model_name"], len(self.herbs), len(self.cats), unfreeze_layers=unfreeze)
            _, unexpected = model.load_state_dict(tsd, strict=False)
            if unexpected:
                raise ValueError(f"Unexpected Qwen tensors: {unexpected}")
            model.to(device).eval()
            tok = AutoTokenizer.from_pretrained(ckpt["model_name"], local_files_only=True)
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token
            self._qwen_model, self._qwen_tok = model, tok
            self._qwen_ckpt = {
                "model_name": ckpt["model_name"],
                "unfreeze_layers": unfreeze,
                "herbs": list(self.herbs),
                "cats": list(self.cats),
                "trainable_state_dict": tsd,
            }
            self.E_qwen_tr = self._encode_qwen_batch(texts)
            self.hub_q = _compute_hub_mean(self.E_qwen_tr, k=30)
            self.has_qwen = True

        if use_frozen_qwen and _local_model_cached(QWEN_MODEL):
            tok = self._qwen_tok or AutoTokenizer.from_pretrained(QWEN_MODEL, local_files_only=True)
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token
            fq_enc = AutoModel.from_pretrained(QWEN_MODEL, local_files_only=True, dtype=torch.float32).to(device).eval()
            self._fq_model, self._fq_tok = fq_enc, tok
            self.E_fq_tr = self._encode_frozen_qwen_batch(texts)
            self.hub_f = _compute_hub_mean(self.E_fq_tr, k=30)
            self.has_frozen_qwen = True

        if background_cases and kb is not None:
            bg_list = [c for c in background_cases if c.cid not in self._cid_set and text_key(c.text) not in self._key_set]
            if len(bg_list) >= 10:
                self._fit_background_transfer(cases, bg_list, kb)

        if self.has_roberta or self.has_bert or self.has_qwen or self.has_frozen_qwen:
            self.r5_alpha = 0.25
        self._refresh_signature()
        return self

    def _ensure_neural_loaded(self) -> None:
        need_rob = self.has_roberta and self._rob_model is None
        need_bert = self.has_bert and self._bert_model is None
        need_qwen = self.has_qwen and self._qwen_model is None
        need_fq = self.has_frozen_qwen and self._fq_model is None
        if not (need_rob or need_bert or need_qwen or need_fq):
            return
        with self._lock:
            need_rob = self.has_roberta and self._rob_model is None
            need_bert = self.has_bert and self._bert_model is None
            need_qwen = self.has_qwen and self._qwen_model is None
            need_fq = self.has_frozen_qwen and self._fq_model is None
            if not (need_rob or need_bert or need_qwen or need_fq):
                return
            torch, _, AutoTokenizer, AutoModel = _import_transformers()
            device = _select_device(torch)
            self._device = device
            bundle = None
            if (need_rob or need_bert or need_qwen) and self._neural_path and Path(self._neural_path).exists():
                bundle = torch.load(self._neural_path, map_location="cpu", weights_only=False)
                if bundle.get("train_hash") != self.train_hash:
                    raise ValueError("Neural checkpoint train_hash mismatch")
            if need_rob and bundle is not None and "roberta" in bundle:
                rc = bundle["roberta"]
                model = _build_encoder_dual(rc["model_name"], len(self.herbs), len(rc["cats"]))
                model.load_state_dict(rc["state_dict"])
                model.to(device).eval()
                self._rob_model = model
                self._rob_tok = AutoTokenizer.from_pretrained(rc["model_name"], local_files_only=True)
            if need_bert and bundle is not None and "bert" in bundle:
                bc = bundle["bert"]
                model = _build_encoder_dual(bc["model_name"], len(self.herbs), len(bc["cats"]))
                model.load_state_dict(bc["state_dict"])
                model.to(device).eval()
                self._bert_model = model
                self._bert_tok = AutoTokenizer.from_pretrained(bc["model_name"], local_files_only=True)
            if need_qwen and bundle is not None and "qwen" in bundle:
                qc = bundle["qwen"]
                model = _build_qwen_dual(qc["model_name"], len(self.herbs), len(qc["cats"]),
                                         unfreeze_layers=int(qc.get("unfreeze_layers", 6)))
                model.load_state_dict(qc["trainable_state_dict"], strict=False)
                model.to(device).eval()
                tok = AutoTokenizer.from_pretrained(qc["model_name"], local_files_only=True)
                if tok.pad_token_id is None:
                    tok.pad_token = tok.eos_token
                self._qwen_model = model
                self._qwen_tok = tok
            if need_fq and _local_model_cached(QWEN_MODEL):
                tok = self._qwen_tok or AutoTokenizer.from_pretrained(QWEN_MODEL, local_files_only=True)
                if tok.pad_token_id is None:
                    tok.pad_token = tok.eos_token
                self._fq_model = AutoModel.from_pretrained(
                    QWEN_MODEL, local_files_only=True, dtype=torch.float32).to(device).eval()
                self._fq_tok = tok

    def _encode_enc_batch(self, model, tok, texts: list[str], bs: int = 128) -> np.ndarray:
        torch, nn, _, _ = _import_transformers()
        device = self._device
        pad_id = tok.pad_token_id or 0
        seqs = [tok.encode(t, truncation=True, max_length=128) for t in texts]
        order = np.argsort([len(s) for s in seqs])
        out = None
        with torch.no_grad():
            for st in range(0, len(order), bs):
                bi = order[st:st + bs]
                bseqs = [seqs[i] for i in bi]
                ml = max(len(s) for s in bseqs)
                ids = torch.full((len(bseqs), ml), pad_id, dtype=torch.long)
                mask = torch.zeros((len(bseqs), ml), dtype=torch.long)
                for r, s in enumerate(bseqs):
                    ids[r, :len(s)] = torch.tensor(s, dtype=torch.long)
                    mask[r, :len(s)] = 1
                h = model.encode(ids.to(device), mask.to(device))
                h = nn.functional.normalize(h, p=2, dim=-1).cpu().numpy().astype(np.float32)
                if out is None:
                    out = np.zeros((len(texts), h.shape[1]), dtype=np.float32)
                out[bi] = np.nan_to_num(h)
        return out if out is not None else np.zeros((0, 1536), dtype=np.float32)

    def _encode_qwen_batch(self, texts: list[str], bs: int = 96) -> np.ndarray:
        torch, nn, _, _ = _import_transformers()
        tok, model, device = self._qwen_tok, self._qwen_model, self._device
        eos_id, pad_id = tok.eos_token_id, tok.pad_token_id
        seqs = []
        for t in texts:
            ids = tok.encode(t, truncation=True, max_length=126)
            if eos_id is not None and (not ids or ids[-1] != eos_id):
                ids = ids + [eos_id]
            seqs.append(ids)
        order = np.argsort([len(s) for s in seqs])
        out = None
        with torch.no_grad():
            for st in range(0, len(order), bs):
                bi = order[st:st + bs]
                bseqs = [seqs[i] for i in bi]
                ml = max(len(s) for s in bseqs)
                ids = torch.full((len(bseqs), ml), pad_id, dtype=torch.long)
                mask = torch.zeros((len(bseqs), ml), dtype=torch.long)
                lidx = []
                for r, s in enumerate(bseqs):
                    ids[r, :len(s)] = torch.tensor(s, dtype=torch.long)
                    mask[r, :len(s)] = 1
                    lidx.append(len(s) - 1)
                h = model.encode(ids.to(device), mask.to(device), torch.tensor(lidx, device=device))
                h = nn.functional.normalize(h, p=2, dim=-1).cpu().numpy().astype(np.float32)
                if out is None:
                    out = np.zeros((len(texts), h.shape[1]), dtype=np.float32)
                out[bi] = np.nan_to_num(h)
        return out if out is not None else np.zeros((0, 2048), dtype=np.float32)

    def _encode_frozen_qwen_batch(self, texts: list[str], bs: int = 128) -> np.ndarray:
        torch, nn, _, _ = _import_transformers()
        tok, enc, device = self._fq_tok, self._fq_model, self._device
        eos_id, pad_id = tok.eos_token_id, tok.pad_token_id
        seqs = []
        for t in texts:
            ids = tok.encode(t, truncation=True, max_length=126)
            if eos_id is not None and (not ids or ids[-1] != eos_id):
                ids = ids + [eos_id]
            seqs.append(ids)
        order = np.argsort([len(s) for s in seqs])
        out = None
        with torch.no_grad():
            for st in range(0, len(order), bs):
                bi = order[st:st + bs]
                bseqs = [seqs[i] for i in bi]
                ml = max(len(s) for s in bseqs)
                ids = torch.full((len(bseqs), ml), pad_id, dtype=torch.long)
                mask = torch.zeros((len(bseqs), ml), dtype=torch.long)
                lidx = []
                for r, s in enumerate(bseqs):
                    ids[r, :len(s)] = torch.tensor(s, dtype=torch.long)
                    mask[r, :len(s)] = 1
                    lidx.append(len(s) - 1)
                hs = enc(input_ids=ids.to(device), attention_mask=mask.to(device)).last_hidden_state.float()
                last = hs[torch.arange(hs.size(0), device=device), torch.tensor(lidx, device=device)]
                h = nn.functional.normalize(last, p=2, dim=-1).cpu().numpy().astype(np.float32)
                if out is None:
                    out = np.zeros((len(texts), h.shape[1]), dtype=np.float32)
                out[bi] = np.nan_to_num(h)
        return out if out is not None else np.zeros((0, 1024), dtype=np.float32)

    def encode_texts(self, texts: list[str]) -> np.ndarray | None:
        """Encode TCM texts into normalized domain-adapted semantic embeddings (for SkillGraph retrieval)."""
        if not self.fitted or not self.has_roberta or not texts:
            return None
        self._ensure_neural_loaded()
        if self._rob_model is None:
            return None
        with self._lock:
            return self._encode_enc_batch(self._rob_model, self._rob_tok, list(texts))

    def assert_disjoint(self, eval_cases) -> None:
        if not self.fitted:
            return
        all_cids = self._cid_set | self._bg_cid_set
        all_keys = self._key_set | self._bg_key_set
        for c in eval_cases:
            if c.cid in all_cids or text_key(c.text) in all_keys:
                raise ValueError(f"CorpusSkillPrior leaks evaluation case {c.cid}")

    def _featurize(self, text: str, kb, vec_char=None, vec_cue=None):
        vc = self.vec_char if vec_char is None else vec_char
        vq = self.vec_cue if vec_char is None else vec_cue
        X_ch = vc.transform([text])
        if vq is None:
            return X_ch.tocsr()
        match_cues = kb.match_cues if hasattr(kb, "match_cues") else kb.match_symptoms
        cue_doc = " ".join(match_cues(text) + kb.match_symptoms(text))
        return hstack([X_ch, 0.45 * vq.transform([cue_doc])]).tocsr()

    @staticmethod
    def _norm1d(arr: np.ndarray) -> np.ndarray:
        arr = np.maximum(0.0, np.nan_to_num(arr).astype(np.float32, copy=False))
        mx = float(arr.max()) if arr.size else 0.0
        return arr / mx if mx > 1e-6 else np.zeros_like(arr)

    def _mask_sims(self, sims: np.ndarray, text: str, exclude_cid: str | None, exclude_key: str | None,
                   cids: list[str] | None = None, keys: list[str] | None = None) -> np.ndarray:
        if exclude_cid or exclude_key:
            key = exclude_key or text_key(text)
            c_list = self.train_cids if cids is None else cids
            k_list = self.train_keys if keys is None else keys
            for idx, (cid, tkey) in enumerate(zip(c_list, k_list)):
                if cid == exclude_cid or tkey == key:
                    sims[idx] = -1e6
        return sims

    def _softmax_knn(self, sims: np.ndarray, Y_u, Q_r5, *, k: int = 80, tau: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
        kk = min(k, len(sims))
        if kk <= 0:
            z = np.zeros(len(self.herbs), dtype=np.float32)
            return z, z
        idx = np.argpartition(-sims, kk - 1)[:kk] if kk < len(sims) else np.arange(len(sims))
        sv = sims[idx]
        valid = sv > -1e5
        if not np.any(valid):
            z = np.zeros(len(self.herbs), dtype=np.float32)
            return z, z
        idx = idx[valid]
        sv = sv[valid]
        sv = sv - float(sv.max())
        w = np.exp(np.clip(sv / tau, -40.0, 0.0)).astype(np.float32)
        wsum = float(w.sum())
        if wsum <= 1e-8:
            z = np.zeros(len(self.herbs), dtype=np.float32)
            return z, z
        su = self._norm1d((w @ Y_u[idx].toarray()) / wsum)
        sq = self._norm1d((w @ Q_r5[idx].toarray()) / wsum)
        return su, sq

    def predict_detail(self, text: str, kb, *, exclude_cid: str | None = None,
                       exclude_key: str | None = None, limit: int = 60) -> dict:
        if not self.fitted or not text.strip():
            return {"scores": {}, "p5_probs": {}, "r5_specs": {}, "categories": []}
        q_mat = self.Q_r5 if self.Q_r5 is not None else self.Y_r

        # --- View 1: Lexical (Ridge + Sparse BCE + CSLS Softmax kNN + pair synergy) ---
        x = self._featurize(text, kb)
        s_ru = self._norm1d(self.model_u.predict(x).ravel())
        s_rr = self._norm1d(self.model_r.predict(x).ravel())
        sims_x_raw = (self.X_tr @ x.T).toarray().ravel().astype(np.float32)
        sims_x_pos = self._mask_sims(sims_x_raw.copy(), text, exclude_cid, exclude_key)
        k50 = min(50, len(sims_x_pos))
        idx50 = np.argpartition(-sims_x_pos, k50 - 1)[:k50] if k50 < len(sims_x_pos) else np.arange(len(sims_x_pos))
        s50 = np.maximum(0.0, sims_x_pos[idx50])
        w4, w5 = s50 ** 4, s50 ** 5
        s_k4 = self._norm1d((w4 @ self.Y_u[idx50].toarray()) / w4.sum()) if w4.sum() > 0 else np.zeros(len(self.herbs), dtype=np.float32)
        s_k5 = self._norm1d((w5 @ self.Y_r[idx50].toarray()) / w5.sum()) if w5.sum() > 0 else np.zeros(len(self.herbs), dtype=np.float32)
        p0 = 0.42 * s_ru + 0.30 * s_rr + 0.25 * s_k4 + 0.25 * s_k5
        anc = np.argsort(-p0)[:5]
        anc_w = p0[anc]
        if float(anc_w.sum()) > 1e-6:
            p_pair = self._norm1d((anc_w @ self.pair_cond[anc]) / float(anc_w.sum()))
            p_rk = self._norm1d(p0 + 0.18 * p_pair)
        else:
            p_rk = self._norm1d(p0)

        if self.bce_w is not None and self.bce_b is not None:
            logits = (x @ self.bce_w).ravel() + self.bce_b
            p_bce = self._norm1d(1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0))))
            anc_b = np.argsort(-p_bce)[:5]
            anc_bw = p_bce[anc_b]
            if float(anc_bw.sum()) > 1e-6:
                p_bpair = self._norm1d((anc_bw @ self.pair_cond[anc_b]) / float(anc_bw.sum()))
                p_bce = self._norm1d(p_bce + 0.15 * p_bpair)
            p_lex = self._norm1d(0.50 * p_rk + 0.50 * p_bce)
        else:
            p_lex = p_rk

        sx_c = sims_x_raw - (0.50 * self.hub_x if self.hub_x is not None else 0.0)
        sx_c = self._mask_sims(sx_c, text, exclude_cid, exclude_key)
        _, s_xkq_c = self._softmax_knn(sx_c, self.Y_u, q_mat, k=60, tau=0.05)

        # --- Views 2-5: Neural Encoders + CSLS Hubness-Corrected Softmax kNN ---
        self._ensure_neural_loaded()
        p_rbce = p_rr5 = p_bbce = p_br5 = p_qbce = p_qr5 = None
        s_rku = s_rkq = s_bku = s_bkq = s_qku = s_qkq = s_fku = s_fkq = None
        sr_c = sb_c = sq_c = sf_c = None
        e_r = e_fq = None
        cat_acc = None
        cat_w = 0.0

        if self.has_roberta and self._rob_model is not None and self.E_rob_tr is not None:
            torch, nn, _, _ = _import_transformers()
            with self._lock, torch.no_grad():
                ids = self._rob_tok.encode(text, truncation=True, max_length=128)
                ids_t = torch.tensor([ids], dtype=torch.long, device=self._device)
                mask_t = torch.ones_like(ids_t)
                h_emb = self._rob_model.encode(ids_t, mask_t)
                p_rbce = torch.sigmoid(self._rob_model.head_bce(h_emb)).squeeze(0).cpu().numpy().astype(np.float32)
                p_rr5 = torch.softmax(self._rob_model.head_r5(h_emb), dim=-1).squeeze(0).cpu().numpy().astype(np.float32)
                rc = torch.sigmoid(self._rob_model.head_cat(h_emb)).squeeze(0).cpu().numpy().astype(np.float32)
                cat_acc = rc * 0.35 if cat_acc is None else cat_acc + rc * 0.35
                cat_w += 0.35
                e_r = nn.functional.normalize(h_emb, p=2, dim=-1).squeeze(0).cpu().numpy().astype(np.float32)
            sims_r_raw = self.E_rob_tr @ e_r
            sr_c = self._mask_sims(
                sims_r_raw - (0.55 * self.hub_r if self.hub_r is not None else 0.0),
                text, exclude_cid, exclude_key,
            )
            s_rku, s_rkq = self._softmax_knn(sr_c, self.Y_u, q_mat, k=80, tau=0.05)

        if self.has_bert and self._bert_model is not None and self.E_bert_tr is not None:
            torch, nn, _, _ = _import_transformers()
            with self._lock, torch.no_grad():
                ids = self._bert_tok.encode(text, truncation=True, max_length=128)
                ids_t = torch.tensor([ids], dtype=torch.long, device=self._device)
                mask_t = torch.ones_like(ids_t)
                h_emb = self._bert_model.encode(ids_t, mask_t)
                p_bbce = torch.sigmoid(self._bert_model.head_bce(h_emb)).squeeze(0).cpu().numpy().astype(np.float32)
                p_br5 = torch.softmax(self._bert_model.head_r5(h_emb), dim=-1).squeeze(0).cpu().numpy().astype(np.float32)
                bc = torch.sigmoid(self._bert_model.head_cat(h_emb)).squeeze(0).cpu().numpy().astype(np.float32)
                cat_acc = bc * 0.35 if cat_acc is None else cat_acc + bc * 0.35
                cat_w += 0.35
                e_b = nn.functional.normalize(h_emb, p=2, dim=-1).squeeze(0).cpu().numpy().astype(np.float32)
            sims_b_raw = self.E_bert_tr @ e_b
            sb_c = self._mask_sims(
                sims_b_raw - (0.55 * self.hub_b if self.hub_b is not None else 0.0),
                text, exclude_cid, exclude_key,
            )
            s_bku, s_bkq = self._softmax_knn(sb_c, self.Y_u, q_mat, k=80, tau=0.05)

        if self.has_qwen and self._qwen_model is not None and self.E_qwen_tr is not None:
            torch, nn, _, _ = _import_transformers()
            with self._lock, torch.no_grad():
                ids = self._qwen_tok.encode(text, truncation=True, max_length=126)
                eos_id = self._qwen_tok.eos_token_id
                if eos_id is not None and (not ids or ids[-1] != eos_id):
                    ids = ids + [eos_id]
                ids_t = torch.tensor([ids], dtype=torch.long, device=self._device)
                mask_t = torch.ones_like(ids_t)
                lidx = torch.tensor([len(ids) - 1], dtype=torch.long, device=self._device)
                h_emb = self._qwen_model.encode(ids_t, mask_t, lidx)
                p_qbce = torch.sigmoid(self._qwen_model.head_bce(h_emb)).squeeze(0).cpu().numpy().astype(np.float32)
                p_qr5 = torch.softmax(self._qwen_model.head_r5(h_emb), dim=-1).squeeze(0).cpu().numpy().astype(np.float32)
                qc = torch.sigmoid(self._qwen_model.head_cat(h_emb)).squeeze(0).cpu().numpy().astype(np.float32)
                cat_acc = qc * 0.40 if cat_acc is None else cat_acc + qc * 0.40
                cat_w += 0.40
                e_q = nn.functional.normalize(h_emb, p=2, dim=-1).squeeze(0).cpu().numpy().astype(np.float32)
            sims_q_raw = self.E_qwen_tr @ e_q
            sq_c = self._mask_sims(
                sims_q_raw - (0.85 * self.hub_q if self.hub_q is not None else 0.0),
                text, exclude_cid, exclude_key,
            )
            s_qku, s_qkq = self._softmax_knn(sq_c, self.Y_u, q_mat, k=80, tau=0.06)

        if self.has_frozen_qwen and self._fq_model is not None and self.E_fq_tr is not None:
            torch, nn, _, _ = _import_transformers()
            with self._lock, torch.no_grad():
                ids = self._fq_tok.encode(text, truncation=True, max_length=126)
                eos_id = self._fq_tok.eos_token_id
                if eos_id is not None and (not ids or ids[-1] != eos_id):
                    ids = ids + [eos_id]
                ids_t = torch.tensor([ids], dtype=torch.long, device=self._device)
                mask_t = torch.ones_like(ids_t)
                hs = self._fq_model(input_ids=ids_t, attention_mask=mask_t).last_hidden_state.float()
                last = hs[0, len(ids) - 1]
                e_fq = nn.functional.normalize(last, p=2, dim=-1).cpu().numpy().astype(np.float32)
            sims_f_raw = self.E_fq_tr @ e_fq
            sf_c = self._mask_sims(
                sims_f_raw - (0.60 * self.hub_f if self.hub_f is not None else 0.0),
                text, exclude_cid, exclude_key,
            )
            s_fku, s_fkq = self._softmax_knn(sf_c, self.Y_u, q_mat, k=80, tau=0.05)

        # --- Joint Multi-View CSLS Softmax Kernel kNN ---
        sim_parts: list[tuple[float, np.ndarray]] = [(0.24, sx_c)]
        if sr_c is not None:
            sim_parts.append((0.20, sr_c))
        if sb_c is not None:
            sim_parts.append((0.20, sb_c))
        if sq_c is not None:
            sim_parts.append((0.24, sq_c))
        if sf_c is not None:
            sim_parts.append((0.12, sf_c))
        if len(sim_parts) >= 2:
            sw_sum = sum(w for w, _ in sim_parts)
            sj = sum((w / sw_sum) * arr for w, arr in sim_parts)
            sju, sjq = self._softmax_knn(sj, self.Y_u, q_mat, k=100, tau=0.05)
        else:
            sju = sjq = None

        # --- Multi-View Exact Bayes R@5 Combination ---
        has_any_neural = any(v is not None for v in (p_rbce, p_bbce, p_qbce, s_fkq))
        if has_any_neural:
            raw = 0.22 * p_lex
            knn_acc = 0.12 * s_xkq_c
            p5_acc = np.zeros(len(self.herbs), dtype=np.float32)
            r5_acc = np.zeros(len(self.herbs), dtype=np.float32)
            pr_w = 0.0
            if p_rbce is not None:
                raw = raw + 0.18 * self._norm1d(p_rbce) + 0.26 * self._norm1d(p_rr5)
                knn_acc = knn_acc + 0.18 * s_rkq + 0.06 * s_rku
                p5_acc += 0.30 * p_rbce
                r5_acc += 0.30 * p_rr5
                pr_w += 0.30
            if p_bbce is not None:
                raw = raw + 0.18 * self._norm1d(p_bbce) + 0.26 * self._norm1d(p_br5)
                knn_acc = knn_acc + 0.18 * s_bkq + 0.06 * s_bku
                p5_acc += 0.30 * p_bbce
                r5_acc += 0.30 * p_br5
                pr_w += 0.30
            if p_qbce is not None:
                raw = raw + 0.22 * self._norm1d(p_qbce) + 0.30 * self._norm1d(p_qr5)
                knn_acc = knn_acc + 0.24 * s_qkq + 0.08 * s_qku
                p5_acc += 0.40 * p_qbce
                r5_acc += 0.40 * p_qr5
                pr_w += 0.40
            if s_fkq is not None:
                knn_acc = knn_acc + 0.14 * s_fkq + 0.05 * s_fku
            if sjq is not None:
                knn_acc = knn_acc + 0.36 * sjq + 0.10 * sju
            raw = raw + 1.50 * knn_acc
            if pr_w > 0:
                p5_est = p5_acc / pr_w
                r5_est = (r5_acc / pr_w) * 5.0
            else:
                p5_est, r5_est = p_lex, s_fkq
        else:
            raw = p_lex + 0.20 * s_xkq_c
            p5_est, r5_est = p_lex, s_xkq_c

        # --- Optional Strictly-Disjoint General-TCM Background Transfer (for disease blocks) ---
        if self.has_bg_transfer and self.bg_model_u is not None and self.bg_model_q is not None:
            x_bg = self._featurize(text, kb, self.bg_vec_char, self.bg_vec_cue)
            s_bg_u = self._norm1d(self.bg_model_u.predict(x_bg).ravel())
            s_bg_q = self._norm1d(self.bg_model_q.predict(x_bg).ravel())
            sims_bg_x = (self.bg_X @ x_bg.T).toarray().ravel().astype(np.float32)
            sims_bg_x[:self.bg_n_dom] += 0.08
            all_cids = self.train_cids + self.bg_cids
            all_keys = self.train_keys + self.bg_keys
            sims_bg_x = self._mask_sims(sims_bg_x, text, exclude_cid, exclude_key, all_cids, all_keys)
            _, s_bg_xkq = self._softmax_knn(sims_bg_x, self.bg_Y_u, self.bg_Q_r5, k=80, tau=0.05)
            p_bg = 0.40 * s_bg_u + 0.45 * s_bg_q + 0.35 * s_bg_xkq
            bg_dense_w = 0.0
            if self.bg_E_rob is not None and e_r is not None and self.E_rob_tr is not None:
                sims_bg_r = np.concatenate([self.E_rob_tr @ e_r + 0.06, self.bg_E_rob @ e_r]).astype(np.float32)
                if self.bg_hub_r is not None:
                    sims_bg_r = sims_bg_r - 0.50 * self.bg_hub_r
                sims_bg_r = self._mask_sims(sims_bg_r, text, exclude_cid, exclude_key, all_cids, all_keys)
                _, s_bg_rkq = self._softmax_knn(sims_bg_r, self.bg_Y_u, self.bg_Q_r5, k=80, tau=0.05)
                p_bg = p_bg + 0.55 * s_bg_rkq
                bg_dense_w += 0.55
            if self.bg_E_fq is not None and e_fq is not None and self.E_fq_tr is not None:
                sims_bg_f = np.concatenate([self.E_fq_tr @ e_fq + 0.06, self.bg_E_fq @ e_fq]).astype(np.float32)
                if self.bg_hub_f is not None:
                    sims_bg_f = sims_bg_f - 0.55 * self.bg_hub_f
                sims_bg_f = self._mask_sims(sims_bg_f, text, exclude_cid, exclude_key, all_cids, all_keys)
                _, s_bg_fkq = self._softmax_knn(sims_bg_f, self.bg_Y_u, self.bg_Q_r5, k=80, tau=0.05)
                p_bg = p_bg + 0.45 * s_bg_fkq
                bg_dense_w += 0.45
            p_bg = self._norm1d(p_bg)
            w_transfer = 0.35 if bg_dense_w > 0 else 0.25
            raw = self._norm1d(raw) + w_transfer * p_bg

        if self.herb_inv is not None and self.r5_alpha > 0.0:
            raw = self._norm1d(raw) * (self.herb_inv ** self.r5_alpha)
        combined = self._norm1d(raw)

        top_idx = np.argsort(-combined)[:limit]
        scores = {self.herbs[int(j)]: round(float(combined[int(j)]), 4)
                  for j in top_idx if float(combined[int(j)]) > 0.005}
        p5_probs = {self.herbs[int(j)]: round(float(p5_est[int(j)]), 3)
                    for j in top_idx[:16] if float(combined[int(j)]) > 0.01}
        r5_specs = {self.herbs[int(j)]: round(float(r5_est[int(j)]), 3)
                    for j in top_idx[:16] if float(combined[int(j)]) > 0.01}
        top_cats: list[str] = []
        if cat_acc is not None and cat_w > 0 and self.cats:
            cat_probs = cat_acc / cat_w
            top_cats = [self.cats[int(j)] for j in np.argsort(-cat_probs)[:3] if float(cat_probs[int(j)]) >= 0.25]
        return {"scores": scores, "p5_probs": p5_probs, "r5_specs": r5_specs, "categories": top_cats}

    def predict_herbs(self, text: str, kb, *, exclude_cid: str | None = None,
                      exclude_key: str | None = None, limit: int = 30) -> dict[str, float]:
        return self.predict_detail(text, kb, exclude_cid=exclude_cid, exclude_key=exclude_key, limit=limit)["scores"]

    def top_hints(self, text: str, kb, *, limit: int = 12,
                  exclude_cid: str | None = None, exclude_key: str | None = None) -> list[dict]:
        det = self.predict_detail(text, kb, exclude_cid=exclude_cid, exclude_key=exclude_key, limit=max(limit, 16))
        return [
            {
                "herb": h,
                "score": round(s, 3),
                "p5_prob": det["p5_probs"].get(h, round(s, 3)),
                "r5_spec": det["r5_specs"].get(h, round(s, 3)),
                "categories": sorted(kb.categories.get(h, ()))[:2],
            }
            for h, s in list(det["scores"].items())[:limit]
        ]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        neural_path = path.with_suffix(".neural.pt")
        if self.has_roberta or self.has_bert or self.has_qwen:
            import torch
            bundle: dict = {"train_hash": self.train_hash}
            if self.has_roberta and self._rob_ckpt is not None:
                bundle["roberta"] = self._rob_ckpt
            if self.has_bert and self._bert_ckpt is not None:
                bundle["bert"] = self._bert_ckpt
            if self.has_qwen and self._qwen_ckpt is not None:
                bundle["qwen"] = self._qwen_ckpt
            if len(bundle) > 1:
                tmp_n = neural_path.with_suffix(".pt.tmp")
                torch.save(bundle, tmp_n)
                tmp_n.replace(neural_path)
            self._neural_path = str(neural_path)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> CorpusSkillPrior:
        path = Path(path)
        with path.open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise ValueError("invalid CorpusSkillPrior artifact")
        neural_path = path.with_suffix(".neural.pt")
        if neural_path.exists():
            obj._neural_path = str(neural_path)
        return obj
