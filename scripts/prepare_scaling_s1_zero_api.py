"""One-time S1 allowlist materialization. 'unique' is a second, cache-only process."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from scaling_s1_guard import (
    AUDIT, DOCS, GC, GOLD, ORDER, OUT, PTM, ROOT, UNIQUE, WORK, digest, offline,
    read, require, rows, save, save_rows, sha,
)

PARTS = ("train", "valid", "test")
TASKS = ["disease", "syndrome", "treatment", "formula", "drug"]
SPLITS = ("train", "val", "test")
KEYS = ("case_id", "text_key", "patient_group_id")
BASE = set(KEYS) | {"split", "doctor_id", "text", "herbs"}
RATIONALE = {"case_id", "doctor_id", "disease", "syndrome", "treatment"}


def manifest(m, counts):
    require([len(m[s]) for s in SPLITS] == list(counts), "unexpected split size")
    mapping = {cid: s for s in SPLITS for cid in m[s]}
    require(len(mapping) == sum(counts), "duplicate or overlapping IDs")
    return mapping


def checked_text_keys(user):
    """Storage-only reduction. Only two digests leave this function, even on frozen rows."""
    from rskill.data import text_key
    body = user.strip().split("以下是患者的病例：", 1)[-1].lstrip()
    for marker in ("\n\n以下是患者的", "\n以下是患者的", "\n\n请给出", "\n请给出",
                   "请给出中医", "请给出基础", "请给出具体"):
        body = body.split(marker, 1)[0]
    body = re.sub(r"\s+", " ", body).strip()
    require(body, "missing key input")
    x = re.search(r"现病史\s*[:：](.*)", body, re.DOTALL)
    return text_key(body), text_key(x.group(1) if x else body)


def first_users(batch, offsets):
    """Arrow projection by exact row and role, no system prompts converted to Python."""
    import pyarrow.compute as pc
    prompts = batch.column("prompt").take(offsets)
    messages = pc.list_flatten(prompts)
    mask = pc.equal(messages.field("role"), "user")
    parents = pc.list_parent_indices(prompts).filter(mask)
    require(parents.to_pylist() == list(range(len(offsets))), "misaligned user slots")
    return messages.field("content").filter(mask)


def project(batch, partition, offset, mapping, key_rows, identities):
    """Decode only allowlisted task payloads. Frozen rows contribute key digests alone."""
    require(batch.num_rows % 5 == 0 and offset % 5 == 0, "misaligned source block")
    ids = [f"gc_{partition}_{(i+offset)//5:05d}" for i in range(0, batch.num_rows, 5)]
    require(all(cid in mapping for cid in ids), "source outside manifest")
    allowed = [i for i, cid in enumerate(ids) if mapping[cid] in ("train", "val")]
    frozen = [i for i, cid in enumerate(ids) if mapping[cid] == "test"]
    require(len(allowed) + len(frozen) == len(ids))
    # Only source index, physician and the first user message are needed for frozen keys.
    if frozen:
        idx = [5*i for i in frozen]
        src = batch.column("data_source").take(idx)
        orig = batch.column("extra_info").field("index").take(idx)
        users = first_users(batch, idx)
        for j, i in enumerate(frozen):
            tk, xk = checked_text_keys(users[j].as_py())
            di = sha(src[j].as_py().split("_", 1)[0] + "\0" + orig[j].as_py())
            key_rows[ids[i]] = (tk, xk, di)
    if not allowed:
        return
    targets = [5*i+k for i in allowed for k in range(5)]
    src = batch.column("data_source").take(targets).to_pylist()
    orig = batch.column("extra_info").field("index").take(targets).to_pylist()
    skills = batch.column("ability").take(targets).to_pylist()
    users = first_users(batch, [5*i for i in allowed])
    answers = batch.column("reward_model").field("ground_truth").take(targets)
    for j, i in enumerate(allowed):
        cid = ids[i]
        a = j*5
        require(skills[a:a+5] == TASKS, "wrong task order")
        doc = src[a].split("_", 1)[0]
        require(len(set(orig[a:a+5])) == 1 and len(set(src[a:a+5])) == 5,
                "inconsistent visit identity")
        source_lines = []
        for k in range(5):
            s, o = src[a+k], orig[a+k]
            require(doc and o and s.split("_", 1)[0] == doc, "invalid task identity")
            # Repeated patient indices are legal. The exact ordinal determines the visit.
            prior = identities.setdefault((partition, s, o), cid)
            require(mapping[prior] == mapping[cid], "source identity crosses splits")
            source_lines.append(f"{k}|{s}|{o}")
        user = users[j].as_py()
        key_rows[cid] = (*checked_text_keys(user), sha(doc + "\0" + orig[a]))
        yield cid, doc, user, answers.slice(a, 5).to_pylist(), sha("\n".join(source_lines))


def patient_groups(keys):
    # Same within-component root as load_gancao_emr: earliest source row.
    parent = {cid: cid for cid in keys}
    rank = {cid: i for i, cid in enumerate(keys)}

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for col in range(3):
        seen = {}
        for cid, triple in keys.items():
            x, y = root(cid), root(seen.setdefault(triple[col], cid))
            if rank[x] < rank[y]:
                x, y = y, x
            parent[x] = y
    return {cid: "pg_" + root(cid) for cid in keys}


def isolation(work_rows, frozen):
    groups = {s: [set() for _ in KEYS] for s in SPLITS}
    for r in work_rows:
        require(r["split"] in ("train", "val"), "unexpected working split")
        for j, key in enumerate(KEYS):
            groups[r["split"]][j].add(sha(r[key]))
    groups["test"] = frozen
    out = {"unique": {s: dict(zip(KEYS, map(len, vals))) for s, vals in groups.items()}}
    for label, l, r in (("train_val", groups["train"], groups["val"]),
                        ("work_frozen", [x | y for x, y in zip(groups["train"], groups["val"])], frozen)):
        out[label] = {k: len(x & y) for k, x, y in zip(KEYS, l, r)}
        require(not any(out[label].values()), "Gancao isolation failure")
    return out


def check_schema(r, fields):
    require(set(r) == fields, "unexpected fields")
    for k, v in r.items():
        if k in ("disease", "syndrome", "treatment", "herbs"):
            require(type(v) is list and all(type(h) is str for h in v), "nested gold")
        else:
            require(type(v) is str and v, "invalid scalar")


def p1_order(by_id, identity):
    docs = read(GC / "p1_single_doctor_splits.json")["doctors"]
    order = {d: {s: docs[d][s + "_case_ids"] for s in ("train", "val")} for d in DOCS}
    expected = [(cid, d, s, ix) for d in DOCS for s in ("train", "val")
                for ix, cid in enumerate(order[d][s])]
    for d in DOCS:
        require(order[d]["train"] == sorted(c for c, r in by_id.items()
                                            if r["doctor_id"] == d and r["split"] == "train")[:500])
        require(len(set(order[d]["val"])) == len(order[d]["val"]) == 100)
    require(len(expected) == len(set(t[0] for t in expected)) == 1800)
    with (GC / "p1_3doc_train_val.jsonl").open("rb") as f:
        for raw, (cid, d, s, ix) in zip(f, expected, strict=True):
            # Read only the order header and identity fingerprint. No P1 predictions/gold.
            m = re.match(rb'^\{"case_id":"([^"]+)","doctor_id":"([^"]+)","split":"([^"]+)","order":(\d+),', raw)
            require(m and tuple(x.decode() for x in m.groups()) == (cid, d, s, str(ix)))
            require(by_id[cid]["doctor_id"] == d and by_id[cid]["split"] == s)
            require(b'"source_identity_sha256":"' + identity[cid].encode() + b'"' in raw)
    save(ORDER, order)
    require(read(ORDER) == order)


def prepare_gc():
    import pyarrow as pa
    import pyarrow.parquet as pq
    from rskill.data import HerbNormalizer, _extract_raw_emr, _parse_answer_list, text_key
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    norm = HerbNormalizer.from_repo()
    meta = read(GC / "splits.json")
    require(meta["meta"]["seed"] == 42)
    m = meta["splits"]
    mapping = manifest(m, (18000, 2000, 5000))
    by_id, gold, identities, sources, key_rows = {}, {}, {}, {}, {}
    for part, size in zip(PARTS, (18000, 2000, 5000)):
        path = ROOT / "data/raw/gancao_tcm_instruct" / (part + ".parquet")
        pf = pq.ParquetFile(path, pre_buffer=False)
        require(pf.metadata.num_rows == size*5)
        offset = 0
        for b in pf.iter_batches(batch_size=1000, use_threads=False, columns=[
                "prompt", "data_source", "extra_info.index", "ability", "reward_model.ground_truth"]):
            for cid, doc, user, answers, fingerprint in project(b, part, offset, mapping, key_rows, identities):
                require(cid not in by_id and mapping[cid] in ("train", "val"))
                sources[cid] = fingerprint
                try:
                    text = _extract_raw_emr(user)
                except ValueError:
                    raise ValueError("unsafe prompt boundary") from None
                require(text_key(text) == key_rows[cid][0])
                labels = {k: _parse_answer_list(v) for k, v in zip(TASKS, answers) if k != "formula"}
                r = dict(case_id=cid, doctor_id=doc, split=mapping[cid], text=text,
                         text_key=key_rows[cid][0], herbs=norm.normalize_list(labels.pop("drug")))
                if mapping[cid] == "val":
                    gold[cid] = dict(case_id=cid, doctor_id=doc, **labels)
                else:
                    r.update(labels)
                by_id[cid] = r
            offset += b.num_rows
        require(offset == size*5)
        pf.close()
    require(set(key_rows) == set(mapping) and set(by_id) == set(m["train"] + m["val"]))
    require(set(gold) == set(m["val"]))
    groups = patient_groups({cid: key_rows[cid] for p in PARTS
                             for cid in sorted(x for x in key_rows if x.startswith("gc_" + p + "_"))})
    frozen = [{sha(c) for c in m["test"]}, {sha(key_rows[c][0]) for c in m["test"]},
              {sha(groups[c]) for c in m["test"]}]
    for cid, r in by_id.items():
        r["patient_group_id"] = groups[cid]
        check_schema(r, BASE if r["split"] == "val" else BASE | (RATIONALE - {"case_id", "doctor_id"}))
    for r in gold.values():
        check_schema(r, RATIONALE)
    audit = isolation(by_id.values(), frozen)
    for s in SPLITS:
        for key, field in (("text_key", "unique_text_keys"), ("patient_group_id", "unique_patient_groups")):
            require(audit["unique"][s][key] == meta[field][s])
    counts = {s: dict(Counter(by_id[c]["doctor_id"] for c in m[s])) for s in ("train", "val")}
    require(len(counts["train"]) == 10 and counts["train"].keys() == counts["val"].keys()
            and set(counts["val"].values()) == {200} and sum(counts["train"].values()) == 18000)
    p1_order(by_id, sources)
    save_rows(WORK, (by_id[c] for c in m["train"] + m["val"]))
    save_rows(GOLD, (gold[c] for c in m["val"]))
    require(list(rows(WORK)) == [by_id[c] for c in m["train"] + m["val"]])
    require(list(rows(GOLD)) == [gold[c] for c in m["val"]])
    require(isolation(rows(WORK), frozen) == audit)
    return dict(isolation=audit, counts=counts, split_seed=42, canonical_counts=meta["counts"],
                p1_order_and_identity_verified=1800, task_rows_verified=5*len(sources),
                repeated_task_indices=5*len(sources)-len(identities),
                task_identity_digest=sha("\n".join(sources[c] for c in sorted(sources))),
                frozen_answer_rows_selected=0, frozen_case_objects=0, frozen_key_checks=len(frozen[0]),
                manifest_sha256=digest(GC / "splits.json"), readback=True)


def ptm_projection(f, mapping):
    seen = set()
    for raw in f:
        m = re.match(rb'^\s*\{\s*"cid"\s*:\s*"([a-zA-Z0-9_]+)"\s*,', raw)
        require(m, "PTM first field must be cid")
        cid = m.group(1).decode("ascii")
        require(cid in mapping and cid not in seen, "unknown or repeated PTM key")
        seen.add(cid)
        if mapping[cid] == "test":
            continue
        require(mapping[cid] in ("train", "val"))
        r = json.loads(raw)
        require(r["split"] == mapping[cid] and cid == r["cid"])
        yield {k: r[k] for k in ("cid", "split", "desc", "herbs")}
    require(seen == set(mapping), "PTM source incomplete")


def ptm_stats(path, allowed):
    from rskill.data import text_key
    keys = {"train": set(), "val": set()}
    ids = set()
    counts = Counter()
    for r in rows(path):
        s = r["split"]
        require(s in keys and r["cid"] not in ids and allowed[r["cid"]] == s)
        require(set(r) == {"cid", "split", "desc", "herbs"})
        require(type(r["desc"]) is str and type(r["herbs"]) is list and all(type(h) is str for h in r["herbs"]))
        ids.add(r["cid"])
        counts[s] += 1
        keys[s].add(text_key(r["desc"].strip()))
    return dict(counts=dict(counts), text_key_overlap=len(keys["train"] & keys["val"]),
                train_val_id_overlap=0, frozen_ids_in_cache=0)


def prepare_ptm():
    src = ROOT / "data/processed"
    mapping = manifest(read(src / "splits.json"), (27746, 1000, 5019))
    with (src / "cases.jsonl").open("rb") as f:
        save_rows(PTM, ptm_projection(f, mapping))
    stats = ptm_stats(PTM, mapping)
    require(stats["counts"] == {"train": 27746, "val": 1000})
    return dict(before=stats, manifest_sha256=digest(src / "splits.json"),
                frozen_id_headers_skipped=5019, frozen_records_decoded=0)


def unique():
    from rskill.data import load_ptm_unique, text_key
    meta = read(OUT / "whitelist.json")
    require(meta["sha256"][PTM.name] == digest(PTM))
    allowed = {r["cid"]: r["split"] for r in rows(PTM)}
    require(meta["ptm"]["before"] == ptm_stats(PTM, allowed))
    cases, _, stats = load_ptm_unique(PTM, chunk_size=96)
    train = {c.text_key for c in cases if c.split == "train"}
    val = {c.text_key for c in cases if c.split == "val"}
    # Remove BOTH sides of residual normalized-key collisions, never reassign a split.
    collisions = train & val
    keep = {c.case_id for c in cases if c.text_key not in collisions}
    save_rows(UNIQUE, (r for r in rows(PTM) if r["cid"] in keep))
    final = ptm_stats(UNIQUE, allowed)
    require(not final["text_key_overlap"] and sum(final["counts"].values()) == len(keep))
    save(OUT / "unique.json", dict(method="load_ptm_unique on physical train+val only", filter=stats,
         source_sha256=digest(PTM), sha256=digest(UNIQUE), after=final,
         residual_keys=len(collisions), residual_rows_removed=len(cases)-len(keep), offline=AUDIT))
    print("PTM Unique", final, "residual keys", len(collisions))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("prepare", "unique"))
    args = ap.parse_args()
    offline(args.stage)
    if args.stage == "unique":
        unique()
        return
    require(not (OUT / "whitelist.json").exists(), "sealed cache already exists")
    gc = prepare_gc()
    print("Gancao", gc["isolation"], flush=True)
    ptm = prepare_ptm()
    print("PTM", ptm["before"], flush=True)
    save(OUT / "whitelist.json", dict(gancao=gc, ptm=ptm, offline=AUDIT,
         sha256={p.name: digest(p) for p in (WORK, GOLD, ORDER, PTM)},
         preparation_code_sha256=digest(Path(__file__)), guard_sha256=digest(Path(__file__).with_name("scaling_s1_guard.py"))))


if __name__ == "__main__":
    main()
