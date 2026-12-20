# Benchmarks

## Rules

- **Two separate benchmarks.** `narrow` is the original 80 plates and 20 linear bearing blocks.
  `broad` has 5 or 6 parts from each of 17 DraftForge families. Scores are never combined.
- **Fixed contents.** `configs/benchmarks.json` holds hashes of each benchmark's part list, drawings,
  reference scripts and published sizes. `vcm eval` refuses to run if anything differs.
- **Held out.** Every part comes from DraftForge's test split. `broad` also leaves out every test part
  in `configs/used_test_parts.json`, which earlier experiments had scored.
- **Never train on twins.** DraftForge's simplest parts repeat across its splits.
  `configs/never_train_on.json` lists the training parts with the same shape as a benchmark part.
  Leave them out of any fine-tuning data. DraftForge's `dirty` copies of listed parts count too.
- **One attempt.** Every model gets the same prompt and drawing, no tools and no retry. A failed call,
  script or check stays in every total.

## How parts were chosen for `broad`

A family needs enough suitable test parts: a clean drawing with no lubrication holes, countersinks,
or tapped or external threads marked in DraftForge's metadata. Clevises and eyebolts always have external threads.
Linear bearing blocks were used up by `narrow`. Within a family, its kinds of part are taken in turn
and no shape appears twice. The seed is in `src/vcm/dataset.py`.

## Metrics

| Metric | Meaning |
|---|---|
| Script ran | The script ran and made a shape |
| Valid solid | The shape is one closed, valid solid |
| Shape correct | Geometrically equivalent to the reference, whichever way round it is |
| Shape and orientation correct | Also placed the way the drawing shows |
| Micro average | Every part counts equally |
| Macro average | Every family counts equally |
| Volume error, surface distance | How far off a part is. These describe a part and never decide its verdict |
| Model time, tokens, cost | Time for the model call alone; cost at API prices, for models that have one |

Six parts say little about a family, so treat per-family rates as hints.

## What a run keeps

Each folder in `runs/eval/` holds the prompt, reply format, settings and checker version in `run.json`,
and for every part the raw reply, event log, script, STEP files and verdict. `scores.json` and
`parts.csv` hold the results. `vcm eval --rescore RUN` checks the saved parts again after a checker
change, and `--rebuild` also reruns the saved scripts. Neither calls the model, and earlier verdicts
are kept beside the new ones.

## Qwen settings

Local Qwen models run without thinking, with their own sampling settings and a fixed seed. With
thinking on, 4B used its whole 15 minutes on each of two training parts, still deciding which view
was which, and gave no answer. A run of 100 parts would take about a day and score nothing. Greedy
decoding makes Qwen repeat itself, so its makers advise against it.

## Testing another model

`--model ollama:NAME` runs any model that Ollama serves, including a fine-tuned one. To add another
service, write a class with the two methods of `Model` in `src/vcm/model.py`.
