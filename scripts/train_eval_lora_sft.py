#!/usr/bin/env python3
"""Same-Data Parameter Fine-Tuning Baseline: Qwen2.5-7B-Instruct LoRA SFT Trainer & Evaluator.

Trains a standard full-linear LoRA adapter (`r=16, alpha=32`, q/k/v/o/gate/up/down) in `bfloat16`
strictly on `splits['train'][:n_train]` (assistant-only token loss, cosine LR schedule), persists
pre-reveal greedy test predictions to `<out_dir>/Qwen2.5_7B_LoRA_SFT/rollouts/<cid>.json` (compatible
with `scripts/run_hlffy.py benchmark --import_llm_dirs`), and scores post-reveal metrics.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

import _bootstrap  # noqa: F401
from tcm_evo.cli import resources_from_config
from tcm_evo.dual_skill.agent import score_prediction, summarize_metrics
from tcm_evo.dual_skill.io_utils import load_dual_config, parse_json_object, save_json

SFT_SYSTEM_PROMPT = (
    "你是中医临床辨证开方专家。请根据患者病案描述独立辨证施治，"
    "按临床重要度降序输出规范中药处方 JSON 对象：{\"herbs\": [\"药1\", \"药2\", ...]}。"
)


def _top20_herbs(cases: list) -> set[str]:
    hc = collections.Counter(h for c in cases for h in set(c.herbs))
    return {h for h, _ in hc.most_common(20)}


def _build_sft_example(tokenizer, case, *, max_len: int = 768) -> dict[str, list[int]]:
    user_msg = json.dumps({"case_text": case.text}, ensure_ascii=False)
    target_msg = json.dumps({"herbs": list(dict.fromkeys(case.herbs))}, ensure_ascii=False)

    prompt_msgs = [
        {"role": "system", "content": SFT_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": target_msg}]

    prompt_ids = tokenizer.apply_chat_template(prompt_msgs, tokenize=True, add_generation_prompt=True)
    full_ids = tokenizer.apply_chat_template(full_msgs, tokenize=True, add_generation_prompt=False)
    if len(full_ids) > max_len:
        full_ids = full_ids[:max_len]
    p_len = min(len(prompt_ids), len(full_ids))
    labels = [-100] * p_len + full_ids[p_len:]
    return {"input_ids": full_ids, "labels": labels}


def _parse_sft_response(raw_text: str, kb, *, apply_safety: bool = True) -> tuple[list[str], bool]:
    data, status = parse_json_object(raw_text, strip_fences=True)
    raw_herbs: list[str] = []
    if status != "invalid" and isinstance(data, dict) and isinstance(data.get("herbs"), list):
        raw_herbs = [str(x).strip() for x in data["herbs"] if isinstance(x, str) and str(x).strip()]
    else:
        raw_herbs = kb.lexicon.tokenize(raw_text)
    norm, _ = kb.lexicon.normalize_list(raw_herbs)
    dedup = list(dict.fromkeys(norm))[:12]
    raw_safe = not bool(kb.safety.violations(dedup))
    if not apply_safety:
        return dedup, raw_safe
    safe: list[str] = []
    for h in dedup:
        if not kb.safety.violations(safe + [h]):
            safe.append(h)
            if len(safe) >= 12:
                break
    return safe, raw_safe


def _generate_herbs_batch(model, tokenizer, cases: list, kb, device, *, eval_batch_size: int, max_len: int, max_new_tokens: int, pad_id: int) -> list[tuple[str, list[str], bool]]:
    model.eval()
    prev_cache = model.config.use_cache
    model.config.use_cache = True
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    prompts_list = [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SFT_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps({"case_text": c.text}, ensure_ascii=False)},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for c in cases
    ]
    outputs: list[tuple[str, list[str], bool]] = []
    with torch.no_grad():
        for st in range(0, len(cases), eval_batch_size):
            b_prompts = prompts_list[st : st + eval_batch_size]
            enc = tokenizer(b_prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(device)
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            for r_i in range(len(b_prompts)):
                raw_txt = tokenizer.decode(gen[r_i, in_len:], skip_special_tokens=True).strip()
                herbs, raw_safe = _parse_sft_response(raw_txt, kb, apply_safety=True)
                outputs.append((raw_txt, herbs, raw_safe))
    model.config.use_cache = prev_cache
    tokenizer.padding_side = prev_side
    return outputs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model_path", default="/mnt/local/wxy/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--method_name", default="Qwen2.5_7B_LoRA_SFT")
    ap.add_argument("--n_train", type=int, default=3000)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--eval_start", type=int, default=0)
    ap.add_argument("--n_eval", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--val_select", action="store_true", help="Select best epoch strictly on splits['val'] before final eval")
    ap.add_argument("--n_val_select", type=int, default=250)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--eval_batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=768)
    ap.add_argument("--max_new_tokens", type=int, default=160)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    cfg = load_dual_config(args.config, list(args.set))
    kb, splits, _ = resources_from_config(cfg)

    train_cases = splits["train"][: args.n_train] if args.n_train > 0 else splits["train"]
    eval_slice = splits[args.split][args.eval_start :]
    eval_cases = eval_slice[: args.n_eval] if args.n_eval > 0 else eval_slice

    # Strictly assert zero CID or text_key overlap between train and eval
    tr_cids = {c.cid for c in train_cases}
    tr_tkeys = {c.text_key for c in train_cases}
    assert not (tr_cids & {c.cid for c in eval_cases}), "CID leakage between LoRA train and eval!"
    assert not (tr_tkeys & {c.text_key for c in eval_cases}), "text_key leakage between LoRA train and eval!"

    out_root = Path(args.out_dir)
    arm_dir = out_root / args.method_name
    ro_dir = arm_dir / "rollouts"
    ro_dir.mkdir(parents=True, exist_ok=True)

    print(f"[lora_sft] Loading tokenizer & model from {args.model_path}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    examples = [_build_sft_example(tokenizer, c, max_len=args.max_len) for c in train_cases]
    n_tr = len(examples)
    steps_per_epoch = math.ceil(n_tr / (args.batch_size * args.grad_accum))
    total_steps = max(1, steps_per_epoch * args.epochs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(5, total_steps // 15), num_training_steps=total_steps)

    device = torch.device("cuda:0")
    pad_id = int(tokenizer.pad_token_id)
    g_rng = torch.Generator().manual_seed(args.seed)

    t0 = time.monotonic()
    val_select_cases = splits["val"][: args.n_val_select] if (args.val_select and splits.get("val")) else []
    best_val_p5 = -1.0
    best_epoch = args.epochs
    epoch_val_curve: list[dict] = []
    adapter_dir = arm_dir / "adapter"

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=g_rng).tolist()
        running_loss = 0.0
        n_batches = 0
        optimizer.zero_grad()
        for b_idx, st in enumerate(range(0, n_tr, args.batch_size), 1):
            batch_ex = [examples[i] for i in perm[st : st + args.batch_size]]
            max_l = max(len(x["input_ids"]) for x in batch_ex)
            inp = torch.full((len(batch_ex), max_l), pad_id, dtype=torch.long, device=device)
            att = torch.zeros((len(batch_ex), max_l), dtype=torch.long, device=device)
            lbl = torch.full((len(batch_ex), max_l), -100, dtype=torch.long, device=device)
            for r_i, ex in enumerate(batch_ex):
                L = len(ex["input_ids"])
                inp[r_i, :L] = torch.tensor(ex["input_ids"], dtype=torch.long, device=device)
                att[r_i, :L] = 1
                lbl[r_i, :L] = torch.tensor(ex["labels"], dtype=torch.long, device=device)

            out = model(input_ids=inp, attention_mask=att, labels=lbl)
            loss = out.loss / args.grad_accum
            loss.backward()
            running_loss += float(out.loss.detach().cpu())
            n_batches += 1

            if b_idx % args.grad_accum == 0 or (st + args.batch_size) >= n_tr:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        val_msg = ""
        if val_select_cases:
            val_preds = _generate_herbs_batch(
                model, tokenizer, val_select_cases, kb, device,
                eval_batch_size=args.eval_batch_size, max_len=args.max_len,
                max_new_tokens=args.max_new_tokens, pad_id=pad_id,
            )
            val_m = summarize_metrics([
                score_prediction(h, list(c.herbs), kb) for c, (_, h, _) in zip(val_select_cases, val_preds)
            ])
            vp5 = float(val_m["p@5"])
            epoch_val_curve.append({"epoch": ep, "val_p@5": vp5, "val_f1@5": float(val_m["f1@5"])})
            val_msg = f" | val_P@5={vp5*100:.2f}%"
            if vp5 >= best_val_p5:
                best_val_p5 = vp5
                best_epoch = ep
                model.save_pretrained(adapter_dir)
        print(
            f"[lora_sft] Epoch {ep}/{args.epochs} | loss={running_loss/max(1, n_batches):.4f}{val_msg} | elapsed={time.monotonic()-t0:.1f}s",
            flush=True,
        )

    if not val_select_cases:
        model.save_pretrained(adapter_dir)
    elif best_epoch != args.epochs:
        from peft import PeftModel
        print(f"[lora_sft] Reloading best validation checkpoint from epoch {best_epoch} (val_P@5={best_val_p5*100:.2f}%)...", flush=True)
        base_m = model.unload()
        model = PeftModel.from_pretrained(base_m, adapter_dir)

    # Pre-reveal blind evaluation: persist ALL rollouts to disk BEFORE reading case.herbs!
    t_ev = time.monotonic()
    gen_outs = _generate_herbs_batch(
        model, tokenizer, eval_cases, kb, device,
        eval_batch_size=args.eval_batch_size, max_len=args.max_len,
        max_new_tokens=args.max_new_tokens, pad_id=pad_id,
    )
    rollouts: list[dict] = []
    raw_safe_hits = 0
    for c, (raw_txt, herbs, raw_safe) in zip(eval_cases, gen_outs):
        if raw_safe:
            raw_safe_hits += 1
        ro = {
            "case": c.public(),
            "method": args.method_name,
            "raw_response": raw_txt,
            "herbs": herbs,
            "raw_safe": raw_safe,
        }
        save_json(ro_dir / f"{c.cid}.json", ro)
        rollouts.append(ro)
    print(f"[lora_sft:eval] {len(eval_cases)}/{len(eval_cases)} ({time.monotonic()-t_ev:.1f}s)", flush=True)

    # Post-reveal scoring ONLY AFTER all rollouts exist on disk!
    top20 = _top20_herbs(train_cases)
    per_case = {c.cid: score_prediction(ro["herbs"], list(c.herbs), kb, top20=top20) for c, ro in zip(eval_cases, rollouts)}
    summary = summarize_metrics(list(per_case.values()))
    summary["raw_safety"] = round(raw_safe_hits / max(1, len(eval_cases)), 4)
    save_json(arm_dir / "results.json", {
        "method": args.method_name,
        "n_train": len(train_cases),
        "n_eval": len(eval_cases),
        "epochs": args.epochs,
        "selected_epoch": best_epoch,
        "epoch_val_curve": epoch_val_curve,
        "lora_r": args.lora_r,
        "summary": summary,
        "per_case": per_case,
    })
    print(
        f"[lora_sft] DONE {args.method_name} (n_train={len(train_cases)} -> {args.split}[{args.eval_start}:{args.eval_start+len(eval_cases)}]): "
        f"P@5={summary['p@5']*100:.2f}% R@5={summary['r@5']*100:.2f}% F1@5={summary['f1@5']*100:.2f}% "
        f"F1@1={summary['f1@1']*100:.2f}% Tail={summary['tail_p@5']*100:.2f}% Safety={summary['safety']*100:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
