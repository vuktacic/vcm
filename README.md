# vcm

VCM turns dimensioned engineering drawings into editable CadQuery programs and STEP solids, with an
emphasis on engineering correctness rather than visual similarity.

This is the first milestone: a frontier-model baseline. A model gets one look at a drawing, with no
tools and no second attempt, and writes a CadQuery script. VCM runs that script in a sandbox, checks
that it makes a valid solid, and shows it beside the reference model.

**A valid solid is not necessarily a correct one.** `vcm check` compares a part with a known
reference model; it can't check a drawing that has none. Review every result before using it for
anything real.

On 100 held-out DraftForge drawings, `gpt-6.3-astra` at medium effort got the shape right on 92 (95%
range 85–96%), and both shape and orientation right on 86. These are clean, synthetic drawings of
plates and linear bearing blocks, so expect different results on real prints.

## Requirements

- Linux with [Bubblewrap](https://github.com/containers/bubblewrap) (`bwrap`) and a running systemd
  user session, which enforces the memory limit
- [uv](https://docs.astral.sh/uv/)
- The [Codex CLI](https://github.com/openai/codex) and a ChatGPT account, for converting drawings

## Setup

```sh
uv sync
uv run vcm fetch         # downloads about 190 MB on first use
uv run vcm references    # builds the 16 reference models; expect "16/16 match"
uv run vcm setup-codex   # prints a one-time login command for a separate Codex profile
```

The separate profile keeps your own Codex instructions, memories and connectors out of the baseline.
It also turns off Codex's tools.

## Use

```sh
uv run vcm convert drawing.png --out runs/my-part
uv run vcm smoke
uv run vcm smoke --resume runs/smoke/<run>
```

`convert` takes a PNG or JPEG and writes `generated.py`, `generated.step`, four SVG views and
`result.json`. **The drawing is sent to OpenAI**, so don't use one you aren't allowed to share.

`smoke` converts all 16 parts and writes `report.html` in a new folder under `runs/smoke/`. If it
stops early, for example at a ChatGPT usage limit, resuming keeps the finished parts.

| Exit code | Meaning |
|---|---|
| 0 | `convert`: a valid solid was made. `smoke`: every part was attempted |
| 1 | `convert`: failed, with a named reason. `references`: a model doesn't match |
| 2 | The input or setup is wrong, and nothing was converted |
| 3 | Paused: Codex couldn't complete the call, for example a usage limit, login or outage |

Named failures are `model_call_failed`, `bad_response`, `tool_use`, `script_error`, `timeout`,
`memory_limit`, `no_result` and `invalid_solid`.

For a simple visual demo, run `uv run vcm demo` and open <http://localhost:8000>. Choose a drawing,
and the finished part appears in 3D.

To check a part against a known-good model of it:

```sh
uv run vcm check reference.step generated.step
```

This reports whether the shape is right, whether it is the right way round, and what is wrong.
It compares size, holes, surfaces and any leftover material to 0.01 mm.

### Benchmarks

There are two, with 100 held-out drawings each. Their scores are never combined.

| Name | Parts |
|---|---|
| `narrow` | 80 plates and 20 linear bearing blocks |
| `broad` | 5 or 6 parts from each of 17 families, such as shafts, nuts, knobs, links and housings |

```sh
uv run vcm fetch --eval broad
uv run vcm references --eval broad
uv run vcm eval broad                              # about 100 Codex calls
uv run vcm eval broad --model ollama:qwen3.5:4b    # a local model, on the same terms
```

If a run stops, add `--resume RUN`. To check a saved run again without calling the model, use
`vcm eval --rescore RUN`, and add `--rebuild` to run its saved scripts again first.
[docs/benchmarks.md](docs/benchmarks.md) explains the rules and metrics, and [docs/checker.md](docs/checker.md) what the checker can't
tell.

`--model ollama:NAME` runs a local model in Ollama, and `--model openai:NAME --api-url URL` runs an
OpenAI-compatible server such as `vLLM` or `llama-server`. To compare multiple runs on the same
benchmark side by side, run `uv run vcm compare BASE_RUN CAND_RUN`.

### Fine-tuning (MVP 3)

```sh
uv run vcm sft prepare --preset starter --out runs/sft/datasets/starter
uv run vcm sft import-ollama runs/sft/exports/my-model --name vcm-qwen3.5-2b-sft
uv run vcm sft eval-val --model ollama:vcm-qwen3.5-2b-sft
```

[docs/training.md](docs/training.md) covers dataset contamination guards, local 2B / cloud 2B & 4B
training configs, smoke-testing, GGUF export, and benchmark comparison.

### API-equivalent cost

Conversions use your ChatGPT plan. To see what the same tokens would cost at API prices, point
[ccusage](https://github.com/ccusage/ccusage) at VCM's Codex profile (needs Node.js):

```sh
CODEX_HOME=~/.local/share/vcm/codex-home npx ccusage@latest codex session
```

Use `daily` instead of `session` for totals by day. Only VCM's own calls are counted.

## Development

```sh
uv run pytest            # uses a fake Codex, so it costs nothing
uv run ruff check
uv run ruff format --check
```

## Data

The drawings and reference scripts come from
[DraftForge](https://huggingface.co/datasets/dattasid/draftforge-cad-engineering-drawings) v2.0 by
Siddhartha Datta ([arXiv:2612.23643](https://arxiv.org/abs/2612.23643)), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `configs/smoke_parts.json` lists the parts
used, all from the training split.
