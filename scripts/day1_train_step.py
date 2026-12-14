"""Day 1 walkthrough: a hand-written LoRA training step (no Trainer, no TRL).

Covers: assistant-only label masking, manual shifted cross-entropy (checked against
HF's built-in loss), frozen base vs trainable adapter, gradients, AdamW steps.
Run: python scripts/day1_train_step.py [--steps 5]
CPU fp32. Fictional example only.
"""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=5)
args = ap.parse_args()

torch.manual_seed(42)
cfg = yaml.safe_load((Path(__file__).parents[1] / "configs" / "model.yaml").read_text())
tok = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["revision"])
model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], revision=cfg["revision"], dtype=torch.float32)

# ---- 1) Build one training example with assistant-only labels -------------------------
msgs = [
    {"role": "system", "content": 'Answer with JSON: {"answer": "yes|no|maybe", "explanation": "..."}. Use only the supplied context.'},
    {"role": "user", "content": "Question: Does treatment A improve recovery?\nContext: A small improvement was observed (p=0.12); evidence is inconclusive."},
]
target = '{"answer":"maybe","explanation":"The observed improvement was not statistically significant; the evidence is inconclusive."}'

prompt_ids = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
                 add_special_tokens=False)["input_ids"]
target_ids = tok(target + "<|im_end|>", add_special_tokens=False)["input_ids"]  # model must learn to STOP
input_ids = torch.tensor([prompt_ids + target_ids])                              # (1, T)
labels = torch.tensor([[-100] * len(prompt_ids) + target_ids])                   # -100 = ignored by loss
print(f"T={input_ids.shape[1]}  prompt tokens (masked)={len(prompt_ids)}  target tokens (trained)={len(target_ids)}")
print("decoded trained tokens:", repr(tok.decode([t for t in labels[0].tolist() if t != -100])))

# ---- 2) Wrap with LoRA ----------------------------------------------------------------
print("attention/MLP module names in layer 0:", [n for n, _ in model.named_modules() if ".layers.0." in n and n.count(".") == 4])
lora = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
model = get_peft_model(model, lora)   # freezes ALL base weights, injects trainable A (r x in) and B (out x r)
model.print_trainable_parameters()
trainable = [p for p in model.parameters() if p.requires_grad]
assert all(("lora_" in n) == p.requires_grad for n, p in model.named_parameters()), "base must be frozen, adapter trainable"
print("OK: only lora_* parameters require grad")

model.train()  # (dropout is 0 here so loss is deterministic; real runs use 0.05)
opt = torch.optim.AdamW(trainable, lr=2e-4)

# ---- 3) Manual loss == HF loss? --------------------------------------------------------
logits = model(input_ids=input_ids).logits                  # (1, T, V)
# logits[t] predicts token t+1, so drop the last logit and the first label ("shift")
manual = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)),   # (T-1, V)
                         labels[:, 1:].reshape(-1),                      # (T-1,)
                         ignore_index=-100)                              # mean over trained tokens only
hf = model(input_ids=input_ids, labels=labels).loss
print(f"manual loss={manual.item():.6f}  HF loss={hf.item():.6f}  |diff|={abs(manual-hf).item():.2e}")
assert torch.isfinite(manual)

# ---- 4) Training steps -----------------------------------------------------------------
for step in range(args.steps):
    opt.zero_grad(set_to_none=True)
    logits = model(input_ids=input_ids).logits
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
    loss.backward()                                          # backprop: fills p.grad for adapter params only
    gA = sum(p.grad.norm() ** 2 for n, p in model.named_parameters() if "lora_A" in n and p.grad is not None) ** 0.5
    gB = sum(p.grad.norm() ** 2 for n, p in model.named_parameters() if "lora_B" in n and p.grad is not None) ** 0.5
    base_grads = [n for n, p in model.named_parameters() if "lora_" not in n and p.grad is not None]
    assert not base_grads, "frozen base weights must have no gradients"
    opt.step()                                               # AdamW update of A and B
    print(f"step {step}: loss={loss.item():.4f}  |grad A|={gA.item():.2e}  |grad B|={gB.item():.2e}  finite={torch.isfinite(loss).item()}")
