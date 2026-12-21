# VCM Training Pipeline (MVP 3)

This directory holds the Unsloth / PyTorch LoRA training and GGUF export scripts for Qwen3.5 vision models.

Training dependencies are intentionally kept out of VCM's default `.venv` (which is mounted read-only into `bwrap` CAD sandbox workers). Use either:

1. **Local RTX 4050 (6 GB VRAM, 2B smoke / small runs):** create a separate venv (`.venv-train`) with `uv venv .venv-train && uv pip install --python .venv-train -e '.[train]'`, make sure Ollama is stopped (`ollama stop qwen3.5:2b` / `4b`), and use `training/configs/qwen35_2b_local_4bit.json`.
2. **Cloud GPU (Colab / GCP / UBC ARC Sockeye, 2B/4B full runs):** upload a prepared bundle from `vcm sft prepare` and run `training/colab_sft.ipynb` or `training/train_sft.py` with `qwen35_2b_cloud_bf16.json` or `qwen35_4b_cloud_bf16.json`.

## Standard workflow

```sh
# 1. Build a leak-audited dataset bundle (runs on CPU in seconds)
uv run vcm sft prepare --preset starter --out runs/sft/datasets/starter

# 2. CPU dry-run (checks SHA256 hashes, prompt/schema alignment, and token budget)
uv run python training/train_sft.py \
  --config training/configs/qwen35_2b_local_4bit.json \
  --dataset runs/sft/datasets/starter \
  --out runs/sft/dry-run-starter \
  --dry-run

# 3. Smoke-training benchmark (measures VRAM, RAM, sec/step, projected cost)
.venv-train/bin/python training/train_sft.py \
  --config training/configs/qwen35_2b_local_4bit.json \
  --dataset runs/sft/datasets/smoke \
  --out runs/sft/qwen35_2b_smoke \
  --smoke

# 4. Full training run, then export GGUF + Modelfile for Ollama
.venv-train/bin/python training/train_sft.py \
  --config training/configs/qwen35_2b_cloud_bf16.json \
  --dataset runs/sft/datasets/starter \
  --out runs/sft/qwen35_2b_starter

.venv-train/bin/python training/export_gguf.py \
  --train-run runs/sft/qwen35_2b_starter/train_run.json \
  --out runs/sft/exports/qwen35_2b_starter

# 5. Import into Ollama and evaluate on val first, then frozen benchmarks
uv run vcm sft import-ollama runs/sft/exports/qwen35_2b_starter --name vcm-qwen3.5-2b-sft
uv run vcm sft eval-val --model ollama:vcm-qwen3.5-2b-sft
uv run vcm eval broad --model ollama:vcm-qwen3.5-2b-sft
```
