# vcm

An experiment in turning dimensioned engineering drawings into CadQuery scripts and STEP solids,
scored on IoU (intersection over union).

Interesting learning experiment, but it didn't net much useful.

## What happened

- A frontier model (`gpt-6.3-astra`, one look, no tools) got the shape right on 92 of 100 held-out
  DraftForge plates and bearing blocks.
- A fine-tuned Qwen3.5 2B, trained on about 20k synthetic DraftForge drawings, got 78 of 100 on a
  broader held-out set covering 17 part families.
- On five real shop drawings (inch units, title blocks, GD&T, notes) it got 0 of 5. It read surface
  finish marks as dimensions, ignored the units, made up features from its training families, and
  looped until it ran out of tokens.
- Letting the model check its own solid's measurements and fix them made results slightly worse.

On the `broad` benchmark (100 held-out DraftForge parts from 17 families, one try each):

| Model | Fine-tuning | Valid solids | Shape correct (95% CI) | Mean IoU | Median time |
|---|---|---:|---:|---:|---:|
| `gpt-6.3-astra` (medium) | none | 99 | 96 (90–98%) | 0.990 | 16.0 s |
| `qwen3.5:4b` | none | 0 | 0 (0–4%) | 0.000 | 51.7 s |
| `qwen3.5:2b` | none | 0 | 0 (0–4%) | 0.000 | 40.5 s |
| Qwen3.5 4B `starter` (Q4_K_M) | 1k drawings | 34 | 10 (6–17%) | 0.252 | 42.6 s |
| Qwen3.5 4B `starter` (Q6_K) | 1k drawings | 64 | 23 (16–32%) | 0.481 | 43.5 s |
| Qwen3.5 2B `starter` | 1k drawings | 54 | 23 (16–32%) | 0.426 | 25.4 s |
| Qwen3.5 2B `starter-think` | 1k drawings, thinking | 42 | 22 (15–31%) | 0.330 | 29.3 s |
| Qwen3.5 2B `medium` | 5k drawings | 88 | 61 (51–70%) | 0.809 | 25.6 s |
| Qwen3.5 2B `full` | 19.8k drawings | 97 | **78 (69–85%)** | 0.915 | 22.9 s |

So it learned draftforge, not drawings. Getting further would need real drawings to
train on, I don't have a lot of.

Details are in [docs/training.md](docs/training.md), [docs/benchmarks.md](docs/benchmarks.md) and
[docs/checker.md](docs/checker.md).

## Running it

Needs Linux with [Bubblewrap](https://github.com/containers/bubblewrap), a systemd user session and
[uv](https://docs.astral.sh/uv/). Converting with a frontier model needs the
[Codex CLI](https://github.com/openai/codex); local models run in [Ollama](https://ollama.com).

```sh
uv sync
uv run vcm fetch                                        # about 190 MB
uv run vcm convert drawing.png --out runs/my-part       # sends the drawing to OpenAI
uv run vcm convert drawing.png --out runs/my-part --model ollama:NAME
uv run vcm check reference.step generated.step
uv run vcm eval broad --model ollama:NAME
uv run pytest
```

## Data

Drawings and reference scripts come from
[DraftForge](https://huggingface.co/datasets/dattasid/draftforge-cad-engineering-drawings) v2.0 by
Siddhartha Datta ([arXiv:2612.23643](https://arxiv.org/abs/2612.23643)), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
