"""Day 1 walkthrough: chat template -> token ids -> tensors -> forward pass -> generation.

Run: python scripts/day1_generate.py
Uses the pinned revision in configs/model.yaml. CPU, fp32 (~6 GB RAM).
The example is the fictional one from CLAUDE.md, not real PubMedQA data.
"""
import time
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

cfg = yaml.safe_load((Path(__file__).parents[1] / "configs" / "model.yaml").read_text())
tok = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["revision"])

messages = [
    {"role": "system", "content": 'Answer with JSON: {"answer": "yes|no|maybe", "explanation": "..."}. Use only the supplied context.'},
    {"role": "user", "content": "Question: Does treatment A improve recovery?\nContext: A small improvement was observed (p=0.12); evidence is inconclusive."},
]

# 1) Chat template: structured messages -> ONE string with special tokens.
#    add_generation_prompt=True appends "<|im_start|>assistant\n" so the model continues as assistant.
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print("=== templated text ===\n" + text)

# 2) Tokenize: string -> integer ids. Shape (batch, seq_len).
enc = tok(text, return_tensors="pt", add_special_tokens=False)  # template already has specials
ids = enc["input_ids"]
print("input_ids shape:", tuple(ids.shape), "dtype:", ids.dtype)
print("first 12 (id, piece):", [(i, tok.decode(i)) for i in ids[0][:12].tolist()])

# 3) Load model. fp32 on CPU: bf16/fp16 matmuls are slow or unsupported on many CPUs.
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], revision=cfg["revision"], torch_dtype=torch.float32)
model.eval()
print(f"loaded in {time.time()-t0:.1f}s; params = {sum(p.numel() for p in model.parameters())/1e9:.3f} B")

# 4) Forward pass: logits shape (batch, seq_len, vocab). Logits at position t score token t+1.
with torch.no_grad():
    logits = model(**enc).logits
print("logits shape:", tuple(logits.shape))
top = torch.topk(logits[0, -1].softmax(-1), 5)
print("next-token top5:", [(tok.decode(i), round(p.item(), 3)) for p, i in zip(top.values, top.indices)])

# 5) Deterministic generation (greedy), the decoding mode planned for core comparisons.
t0 = time.time()
with torch.no_grad():
    out = model.generate(**enc, max_new_tokens=80, do_sample=False)
new = out[0, ids.shape[1]:]
print(f"=== generation ({len(new)} new tokens, {time.time()-t0:.1f}s) ===")
print(tok.decode(new, skip_special_tokens=True))
