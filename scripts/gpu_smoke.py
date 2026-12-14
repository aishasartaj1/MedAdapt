"""Remote GPU smoke test (Kaggle/Colab). Not for local CPU.

Stages (each reported pass/fail in reports/gpu_smoke.json, failures don't abort later stages):
  env     : CUDA device, compute capability, bf16 support, library versions
  lora    : fp16 base + LoRA, forward + manual train step (autocast + GradScaler), finite loss, adapter-only grads
  qlora   : NF4 + double quant base + LoRA, same step; reports memory
  trl     : tiny SFTTrainer run (prompt/completion format)
Usage:  python scripts/gpu_smoke.py [--stages env lora qlora trl]
Install first (Kaggle):  pip install -q peft trl bitsandbytes accelerate
"""
import argparse
import json
import platform
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"  # keep in sync with configs/model.yaml
SYSTEM = 'Answer with JSON: {"answer": "yes|no|maybe", "explanation": "..."}. Use only the supplied context.'
USER = "Question: Does treatment A improve recovery?\nContext: A small improvement was observed (p=0.12); evidence is inconclusive."
TARGET = '{"answer":"maybe","explanation":"The observed improvement was not statistically significant; the evidence is inconclusive."}'

results = {}


def mem():
    return {"peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3)}


def stage_env():
    import importlib.metadata as md
    info = {"python": platform.python_version(), "cuda_available": torch.cuda.is_available(), "torch": torch.__version__,
            "torch_cuda_build": torch.version.cuda}
    for p in ["transformers", "peft", "trl", "bitsandbytes", "accelerate", "datasets"]:
        try:
            info[p] = md.version(p)
        except md.PackageNotFoundError:
            info[p] = None
    if torch.cuda.is_available():
        info["device_count"] = torch.cuda.device_count()
        info["device_name"] = torch.cuda.get_device_name(0)
        info["compute_capability"] = list(torch.cuda.get_device_capability(0))
        info["total_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
        info["bf16_supported"] = torch.cuda.is_bf16_supported()  # T4 (sm75): expect False -> use fp16
    return info


def build_batch(tok, device):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}]
    p = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"]
    t = tok(TARGET + "<|im_end|>", add_special_tokens=False)["input_ids"]
    ids = torch.tensor([p + t], device=device)
    labels = torch.tensor([[-100] * len(p) + t], device=device)  # assistant-only loss
    return ids, labels


def train_steps(model, tok, steps=3):
    """Manual loop: autocast fp16 + GradScaler. Adapter weights are fp32 (peft default), base is fp16/NF4."""
    dev = "cuda"
    ids, labels = build_batch(tok, dev)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert trainable and all(("lora_" in n) == p.requires_grad for n, p in model.named_parameters()), "base must be frozen, adapter trainable"
    opt = torch.optim.AdamW(trainable, lr=2e-4)
    scaler = torch.amp.GradScaler("cuda")
    model.train()
    torch.cuda.reset_peak_memory_stats()
    losses = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(input_ids=ids).logits
        loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gnorm = torch.sqrt(sum((p.grad.float() ** 2).sum() for p in trainable if p.grad is not None))
        assert not [n for n, p in model.named_parameters() if "lora_" not in n and p.grad is not None], "base got gradients"
        scaler.step(opt)
        scaler.update()
        losses.append({"loss": loss.item(), "grad_norm": gnorm.item()})
    torch.cuda.synchronize()
    finite = all(map(lambda d: d["loss"] == d["loss"] and abs(d["loss"]) != float("inf") and d["grad_norm"] == d["grad_norm"], losses))
    n_tr = sum(p.numel() for p in trainable)
    n_all = sum(p.numel() for p in model.parameters())
    return {"steps": losses, "all_finite": finite, "trainable_params": n_tr, "total_params": n_all, **mem()}


def stage_lora():
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=REVISION, dtype=torch.float16).to("cuda")
    load_s = time.time() - t0
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    adapter_dtypes = sorted({str(p.dtype) for n, p in model.named_parameters() if "lora_" in n})
    out = train_steps(model, tok)
    out.update(load_seconds=round(load_s, 1), adapter_dtypes=adapter_dtypes)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        model.eval()
        ids, _ = build_batch(tok, "cuda")
        p_len = ids.shape[1] - len(tok(TARGET + "<|im_end|>", add_special_tokens=False)["input_ids"])
        gen = model.generate(input_ids=ids[:, :p_len], max_new_tokens=40, do_sample=False)
    out["sample_generation"] = tok.decode(gen[0, p_len:], skip_special_tokens=True)
    del model
    torch.cuda.empty_cache()
    return out


def stage_qlora():
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)  # T4: fp16 compute, not bf16
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=REVISION, quantization_config=bnb, device_map={"": 0})
    load_s = time.time() - t0
    weights_gb = round(model.get_memory_footprint() / 1e9, 3)
    model = prepare_model_for_kbit_training(model)  # fp32 norms/lm_head, enables grad checkpointing + input grads
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    out = train_steps(model, tok)
    out.update(load_seconds=round(load_s, 1), base_memory_footprint_gb=weights_gb)
    del model
    torch.cuda.empty_cache()
    return out


def stage_trl():
    import trl
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    rows = [{"prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}],
             "completion": [{"role": "assistant", "content": TARGET}]}] * 8
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=REVISION, dtype=torch.float32)  # fp32 master; fp16=True -> AMP
    cfg = SFTConfig(output_dir="/tmp/trl_smoke", max_steps=3, per_device_train_batch_size=2, gradient_accumulation_steps=2,
                    learning_rate=2e-4, fp16=True, logging_steps=1, report_to="none", save_strategy="no",
                    max_length=256, gradient_checkpointing=True, seed=42)
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=Dataset.from_list(rows), processing_class=tok,
                         peft_config=LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    logs = [l for l in trainer.state.log_history if "loss" in l]
    return {"trl_version": trl.__version__, "logged_losses": [l["loss"] for l in logs], **mem()}


STAGES = {"env": stage_env, "lora": stage_lora, "qlora": stage_qlora, "trl": stage_trl}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=list(STAGES))
    ap.add_argument("--out", default=str(ROOT / "reports" / "gpu_smoke.json"))
    a = ap.parse_args()
    torch.manual_seed(42)
    for name in a.stages:
        print(f"\n===== {name} =====", flush=True)
        try:
            results[name] = {"status": "pass", **STAGES[name]()}
        except Exception as e:  # record and continue: we want ALL blockers in one run
            results[name] = {"status": "fail", "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
        print(json.dumps(results[name], indent=2), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=2))
    print("\nSUMMARY:", {k: v["status"] for k, v in results.items()}, "->", a.out)
