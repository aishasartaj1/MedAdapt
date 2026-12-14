# MedAdapt Progress Log

Status labels: **implemented** (code written) / **tested** (tests pass) / **executed** (run for real, output observed). Nothing is "done" without verification.

## Day 1
| Task | Status | Evidence |
|---|---|---|
| Migrate project to MedAdapt (package `finetuneops` -> `medadapt`, pyproject, folders) | executed | `pip install -e .` ok; `import medadapt` resolves to `src/medadapt`; `pytest` 2 passed |
| uv venv (Python 3.11.9) and dependencies | executed | venv `C:\Users\aisha\venvs\finetuneops` (outside OneDrive); torch 2.15.0 CPU, transformers 5.27.1, peft 0.22.0 |
| Pinned model revision | executed | `configs/model.yaml`: Qwen/Qwen2.5-1.5B-Instruct @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, Apache-2.0, 3.10 GB downloaded |
| Local lockfile | executed | `requirements-local.lock` (61 pins, local CPU env only; GPU env pins to be recorded after remote run) |
| CPU generation + chat template/tokenizer walkthrough | executed | `scripts/day1_generate.py`: 68-token prompt, logits (1,68,151936), greedy output valid JSON `"maybe"`; 27 s load, 45 s for 55 tokens |
| Manual LoRA training step | executed | `scripts/day1_train_step.py`: manual loss == HF loss (diff 0), 24 of 92 tokens trained, 1,089,536 / 1,544,803,840 trainable (0.0705%), loss 1.37 -> 0.82 in 5 steps on ONE fictional example (not a result, just a pipeline check), base frozen, grad A = 0 at step 0 (B init to zero) |
| Kaggle/Colab GPU smoke script | implemented (local `env` stage only run) | `scripts/gpu_smoke.py` stages env/lora/qlora/trl. **Not yet run on a GPU** |
| Remote repo | pending push | https://github.com/aishasartaj1/MedAdapt (was empty) |

## Observations worth remembering
- Greedy first-token probabilities for the base model: `{\n` 0.71, `{"` 0.17, markdown fence 0.12 -> the base model sometimes wraps JSON in code fences; parser policy: invalid output counts incorrect, no silent repair.
- Target modules verified in Qwen2.5 layer 0: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj.

## Environment (observed 2026-12-13)
Windows 11, Ryzen 7 8840HS, 15.3 GB RAM, AMD Radeon 780M iGPU, no CUDA, 305 GB disk free. HF/W&B/Kaggle env vars not set. Kaggle GPU type/quota: **not yet verified**.

## Blockers
- Kaggle GPU availability, quota, GPU type (T4 vs P100) and bitsandbytes/TRL install unverified. Needs you to run `scripts/gpu_smoke.py` there.
- W&B not configured (local JSON/CSV logs will be primary).

## Next action
1. User runs `scripts/gpu_smoke.py` on Kaggle (GPU on, Internet on) and shares `reports/gpu_smoke.json`.
2. Meanwhile: Day 2 prep (PubMedQA schema/split audit, no training).

## Commands run
- `git branch -m master main`; `uv venv C:\Users\aisha\venvs\finetuneops --python 3.11`
- `uv pip install --python <venv> -e .` (re-run after rename)
- `python scripts/env_report.py`; `python -m pytest -q`
- `huggingface_hub.snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', revision=989aa79...)`
- `python scripts/day1_generate.py`; `python scripts/day1_train_step.py`
- `uv pip freeze --python <venv> > requirements-local.lock`
