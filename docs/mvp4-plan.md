# MVP 4 plan: self-checking repair on top of 2B full

Draft for review. Nothing here has been built or trained yet.

## Where MVP 3 left off

`vcm-qwen3.5-2b:full-t01` scores 78/100 shape correct on `broad`, with 97/100 valid solids. Of
its 22 misses:

- **3 are failed solids** (1 script error, 2 invalid solids). Only these reach today's
  `--repairs` loop, which triggers on script errors, invalid solids, missing `result` and bad
  replies.
- **19 are wrong shapes**, 9 of them at IoU ≥ 0.80. The script runs and builds a solid, but the
  model misread the drawing. Today's loop never sees these, because nothing at inference time says
  they are wrong.

A look at the weakest families (`plate` 1/6, `disc` 1/5, `graphlink` 2/6) shows the checker is
right and the errors are misreadings:

- `plate-700936`: one line differs from the reference. The drawing dimensions the Ø6 hole 14 mm
  from the top edge, and the model chained it 14 mm from the other hole instead. The other plate
  misses are the same kind: the outline is right and one or two holes are placed from the wrong
  datum.
- `disc-300008`, `disc-300092`: the profile is misread. A zone diameter becomes a bore, or a
  thickness measured symmetric about the mid-plane is built from one face.
- `graphlink-3000161`: two eye distances are swapped and the angle is measured from the wrong
  axis.

So a traceback-repair loop alone, the original MVP 4 idea, would address at most 3 of the 22
misses. The bigger target is the model checking its own solid against the drawing and fixing what
doesn't match.

## Goal

Train 2B full to take one or more extra turns that are shown evidence about its own solid. The
evidence never comes from the reference, which inference doesn't have. On each turn it either keeps
the script or returns a corrected one.

Success is measured on `broad` with a fixed turn budget, alongside single-shot:

- Shape correct goes up from 78/100 with `--repairs 2`, paired against single-shot, with no more
  than 2 parts lost.
- Valid solids don't drop.
- The median time per part stays under about 60 s.

## Feedback the model gets (all from its own solid)

1. **Failures**, as now: the outcome, a short error summary and the traceback.
2. **A feature summary of its own solid**, as text: overall size, and each hole's diameter, depth
   and centre, given relative to the part's outer edges as well as absolute. Most plate misses are
   visible here: "Ø6 at 34 mm from the top edge" against a drawing that says 14.
3. **Renders of its own solid** in the drawing's views (front, top, right), as images next to the
   original drawing. This catches profile and outline errors, such as the disc misses.

Steps 2 and 3 apply to every part, so the model has to learn to answer "this matches, keep it" as
well as to fix things. Without that it will rewrite correct parts and lose them.

## Training data

All parts come from the training split only. The existing leak audit (`broad`, `narrow`,
`never_train_on.json`) runs on every new row.

1. **On-policy mistakes (main source).** Run 2B full single-shot on held-back training parts that
   aren't in the `full` bundle (or on `full` parts, if there aren't enough). Score each with the
   checker. For every wrong or failed result, write a row: the drawing, the model's first script,
   the feedback from the section above, and the reference script as the target.
2. **Keep rows.** Do the same for results that are correct: the feedback shows a match, and the
   target is the unchanged script. Keep these to about 30–40% of the rows so the model doesn't
   learn to always edit.
3. **Synthetic corruptions (top-up).** Take reference scripts and apply the error types seen
   above: move a hole to the wrong datum, swap two dimensions, measure an angle from the wrong
   axis, make a symmetric thickness one-sided, drop a feature. Build the corrupted script, give its
   feedback, and use the reference as the target. This covers families where on-policy mistakes
   are rare.

Rough size: 3–5k repair rows plus the keep rows. The single-shot rows from `full` are mixed back
in so single-shot scores don't drop.

## Work, in order

1. **Feature summary.** Write a function that produces the hole and size summary for any solid.
   The checker already finds holes, so reuse that code. Add tests on a few reference parts.
2. **Render feedback.** Render the drawing's three views for any solid. The eval already writes
   SVGs, so convert those to PNGs at the drawing's scale.
3. **Verify loop.** Extend `convert`/`--repairs` with a `--verify` mode that also gives feedback
   on valid solids. Run 2B full on `sft_val` with it, without new training, to get a baseline. Like
   `--repairs` on medium, I expect it to mostly repeat itself.
4. **On-policy data collection.** Run 2B full single-shot over the chosen training parts, locally
   or on Colab. Locally that's about 25 s a part, so 3,000 parts take about 21 hours. On an L4 with
   batched inference it would be much quicker. The cost is decided before starting.
5. **Dataset builder.** Add `vcm sft prepare --preset repair`, which writes multi-turn rows with
   images on the first and repair turns, runs the leak audit, and enforces a token limit. The
   repair turns add a drawing-sized image or three, so the limit must be checked on real rows.
6. **Training config.** Continue from the 2B full adapter, or train a new LoRA on the mixed set.
   Do a short smoke run first, then the real run on an L4.
7. **Eval.** Run `sft_val` and `broad` single-shot and with `--verify --repairs 2`. Compare both
   against 2B full and write it up in `docs/training.md`.

Nothing in steps 1–5 needs a GPU or Colab compute units. Steps 4 and 6 are the ones to cost and
agree before starting.

## Open questions

- **Images on repair turns.** Each image adds about 2,000 vision tokens. Three renders plus the
  drawing may be too long for 2B at 16k context. One combined render image, or the feature summary
  alone, may be enough. Step 3's baseline will tell.
- **New LoRA or continue.** Continuing from the 2B full adapter is cheaper, but risks single-shot
  getting worse. Mixing single-shot rows back in should guard against that.
- **Where the work lives.** This repo is on `mvp-3`. MVP 4 should probably start on a new `mvp-4`
  branch from `mvp-3`.
