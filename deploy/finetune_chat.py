#!/usr/bin/env python3
"""Fine-tunes the chat model on the terminal's feedback: your corrected answers and the answers you rated up.

1. Download the data (on any machine):
     curl -H "Authorization: Bearer $SYNTH_ADMIN_TOKEN" "https://terminal.brahmanda.com.au/api/chat/dataset?kind=sft" -o chat_sft.jsonl
   Read it through and delete lines you do not want the model to learn from.
2. Train a LoRA adapter (a GPU: the MSI's, or a supercomputer node). The base model must be the Hugging Face version of
   the model Ollama runs (e.g. Qwen/Qwen2.5-7B-Instruct for qwen2.5:7b-instruct), downloaded once:
     pip install torch transformers peft accelerate
     python finetune_chat.py --data chat_sft.jsonl --base Qwen/Qwen2.5-7B-Instruct --out runs/chat_v1
3. Use it in Ollama (the printed commands): convert the merged model to GGUF with llama.cpp, `ollama create`, then set
   that name as the worker's --model (start_synth_worker.bat: SYNTH_MODEL).

Only the assistant's answers are learned (the instructions and the results JSON are context, not targets). The last
10% of conversations (by order in the file) are held out to report validation loss before and after training; keep
the new model only if that drops and prompt_lab.py's answers look better. A few dozen good corrections already help
with tone and the field explanations; it will not teach the model new facts about markets.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path


def load(path: str) -> list:
    rows = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        msgs = r.get("messages")
        if not msgs or msgs[-1].get("role") != "assistant":
            raise SystemExit(f"line {n}: expected {{'messages': [..., {{'role': 'assistant', ...}}]}} (use kind=sft)")
        rows.append(msgs)
    return rows


def encode(tok, msgs: list, max_len: int):
    """Token ids, with labels only on the assistant's answers (-100 on the instructions, results JSON, questions and
    the chat template's role markers)."""
    tmpl = lambda m, gen=False: tok.apply_chat_template(m, tokenize=False, add_generation_prompt=gen)
    pieces, consumed = [], ""                    # (text, learn?)
    for i, msg in enumerate(msgs):
        upto = tmpl(msgs[:i + 1])
        if not upto.startswith(consumed):        # the template rewrites earlier turns (e.g. drops old reasoning):
            head = tmpl(msgs[:-1], True)         # learn only the last answer
            pieces = [(head, False), (tmpl(msgs)[len(head):], True)]
            break
        if msg["role"] == "assistant":
            head = tmpl(msgs[:i], True)
            head = head[len(consumed):] if head.startswith(consumed) and upto.startswith(head) else ""
            pieces += [(head, False), (upto[len(consumed) + len(head):], True)]
        else:
            pieces.append((upto[len(consumed):], False))
        consumed = upto
    ids, labels = [], []
    for text, learn in pieces:
        t = tok(text, add_special_tokens=False)["input_ids"] if text else []
        ids += t
        labels += t if learn else [-100] * len(t)
    if len(ids) > max_len:                       # keep the end: the question and the answer
        ids, labels = ids[-max_len:], labels[-max_len:]
    return ids, labels


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="LoRA fine-tune of the terminal's chat model on its feedback data")
    ap.add_argument("--data", required=True, help="chat_sft.jsonl from /api/chat/dataset?kind=sft")
    ap.add_argument("--base", required=True, help="Hugging Face model id or local folder (the model Ollama runs)")
    ap.add_argument("--out", default="runs/chat_v1")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=6144, help="tokens per conversation (the results JSON is long)")
    ap.add_argument("--accum", type=int, default=8, help="conversations per optimiser step")
    ap.add_argument("--no-merge", action="store_true", help="save only the adapter")
    a = ap.parse_args(argv)

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0); random.seed(0)
    rows = load(a.data)
    if len(rows) < 5:
        raise SystemExit(f"only {len(rows)} conversations: collect more feedback first (aim for 50+)")
    n_val = max(1, len(rows) // 10)
    train_rows, val_rows = rows[:-n_val], rows[-n_val:]
    cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else (torch.float16 if cuda else torch.float32)
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=dtype, device_map="auto" if cuda else None)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    dev = next(model.parameters()).device
    train = [encode(tok, m, a.max_len) for m in train_rows]
    val = [encode(tok, m, a.max_len) for m in val_rows]
    print(f"{len(train)} training and {len(val)} validation conversations; "
          f"longest {max(len(i) for i, _ in train + val)} tokens")

    def loss_of(ids, labels):
        t = torch.tensor([ids], device=dev)
        return model(input_ids=t, labels=torch.tensor([labels], device=dev)).loss

    @torch.no_grad()
    def val_loss():
        model.eval()
        v = sum(loss_of(i, l).item() for i, l in val) / len(val)
        model.train()
        return v

    before = val_loss()
    print(f"validation loss before: {before:.4f}")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = math.ceil(len(train) / a.accum) * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, steps // 10)) * max(0.0, 1 - s / steps))
    model.train()
    best, out = before, Path(a.out)
    for ep in range(a.epochs):
        random.shuffle(train)
        for k, (ids, labels) in enumerate(train):
            (loss_of(ids, labels) / a.accum).backward()
            if (k + 1) % a.accum == 0 or k + 1 == len(train):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
        v = val_loss()
        print(f"epoch {ep + 1}: validation loss {v:.4f}")
        if v < best:
            best = v
            model.save_pretrained(out / "adapter"); tok.save_pretrained(out / "adapter")
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps({"base": a.base, "train": len(train), "val": len(val),
                                                  "val_loss_before": before, "val_loss_best": best, "epochs": a.epochs,
                                                  "lr": a.lr, "rank": a.rank}, indent=1), encoding="utf-8")
    if best >= before:
        print("Validation loss did not improve: keep the current model (try more or better corrections).")
        return 1
    print(f"validation loss {before:.4f} -> {best:.4f}; adapter saved to {out / 'adapter'}")
    if not a.no_merge:
        from peft import PeftModel
        base = AutoModelForCausalLM.from_pretrained(a.base, dtype=dtype)
        merged = PeftModel.from_pretrained(base, out / "adapter").merge_and_unload()
        merged.save_pretrained(out / "merged"); tok.save_pretrained(out / "merged")
        (out / "Modelfile").write_text("FROM ./brahmanda-chat.gguf\nPARAMETER temperature 0.3\nPARAMETER num_ctx 8192\n",
                                       encoding="utf-8")
        print(f"""merged model: {out / 'merged'}
To run it in Ollama:
  python llama.cpp/convert_hf_to_gguf.py {out / 'merged'} --outfile {out / 'brahmanda-chat.gguf'} --outtype q8_0
  cd {out} && ollama create brahmanda-chat -f Modelfile
  python prompt_lab.py --random 5 --model brahmanda-chat,<your current model>     # compare before switching
then set SYNTH_MODEL=brahmanda-chat in start_synth_worker.bat and restart it.""")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
