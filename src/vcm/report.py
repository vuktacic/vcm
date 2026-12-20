"""Static side-by-side HTML report, built only from the files in a run folder."""

import json
from html import escape
from pathlib import Path

from vcm import score
from vcm.check import overlap_text

STYLE = """
:root { color-scheme: light; --ink: #1d2327; --soft: #5c676f; --line: #d5dbdf; }
body { margin: 0 auto; max-width: 1500px; padding: 24px; color: var(--ink);
  background: #f4f6f7; font: 15px/1.5 system-ui, sans-serif; }
h1 { font-size: 22px; margin: 0 0 4px; }
h2 { font-size: 17px; margin: 0; }
h3 { font-size: 13px; margin: 0 0 8px; color: var(--soft); font-weight: 600; }
p { margin: 4px 0; max-width: 80ch; }
.soft { color: var(--soft); }
article { background: #fff; border: 1px solid var(--line); border-radius: 6px;
  padding: 16px; margin-top: 16px; }
header { display: flex; gap: 12px; align-items: baseline; flex-wrap: wrap; }
.outcome { font-weight: 600; }
.ok { color: #1b6e3c; } .failed { color: #a32a1c; } .pending { color: var(--soft); }
.sides { display: grid; gap: 20px; margin-top: 12px;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 340px), 1fr)); }
.views { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.views img { max-height: 260px; object-fit: contain; object-position: left top; }
figure { margin: 0; } figcaption { font-size: 12px; color: var(--soft); }
img { display: block; width: 100%; height: auto; background: #fff; }
dl { display: grid; grid-template-columns: auto 1fr; gap: 2px 12px; margin: 10px 0 0; }
dt { color: var(--soft); } dd { margin: 0; overflow-wrap: anywhere;
  font-variant-numeric: tabular-nums; }
table { border-collapse: collapse; margin: 12px 0; background: #fff; }
th, td { border: 1px solid var(--line); padding: 4px 10px; text-align: left; }
td { font-variant-numeric: tabular-nums; }
ul { margin: 8px 0; padding-left: 20px; overflow-wrap: anywhere; }
.differs { color: #8a5300; font-weight: 600; }
"""


def _size(measured: dict) -> list[float]:
    box = measured["bbox_mm"]
    return [box[i + 3] - box[i] for i in range(3)] if box else []


def _links(run: Path, folder: Path, names: list[str]) -> str:
    return " · ".join(
        f'<a href="{escape((folder / name).relative_to(run).as_posix())}">{escape(name)}</a>'
        for name in names
        if (folder / name).exists()
    )


def _views(run: Path, folder: Path, side: str) -> str:
    figures = []
    for view in ("top", "iso", "front", "right"):  # reads like the sheet: plan above front
        path = folder / f"{side}-{view}.svg"
        if path.exists():
            source = escape(path.relative_to(run).as_posix())
            alt = f"{side} model, {view} view"
            figures.append(
                f"<figure><figcaption>{view}</figcaption>"
                f'<img loading="lazy" alt="{alt}" src="{source}"></figure>'
            )
    return f'<div class="views">{"".join(figures)}</div>' if figures else ""


def _numbers(measured: dict | None, reference: dict | None = None) -> str:
    """Size and volume, with the difference from reference when one is given."""
    if not measured or not measured["bbox_mm"]:
        return ""
    size, volume = _size(measured), measured["volume_mm3"]
    size_text = " × ".join(f"{round(v, 3):g}" for v in size)
    volume_text = f"{volume:,.0f}"
    if reference:
        if any(abs(a - b) > 0.01 for a, b in zip(size, _size(reference), strict=True)):
            size_text += ' <span class="differs">differs</span>'
        change = 100 * (volume / reference["volume_mm3"] - 1)
        mark = ' class="differs"' if abs(change) > 0.1 else ""
        decimals = 1 if abs(change) >= 0.1 or change == 0 else 3
        volume_text += f" <span{mark}>({change + 0.0:+.{decimals}f}%)</span>"
    return (
        f"<dl><dt>Size, mm</dt><dd>{size_text}</dd><dt>Volume, mm³</dt><dd>{volume_text}</dd></dl>"
    )


def _check(check: dict | None) -> str:
    """Why a checked part failed."""
    if not check or check["status"] == "no_solid":
        return ""
    if check["status"] == "not_checked":
        return f'<p class="failed">Not checked: {escape(check["detail"])}</p>'
    problems = [p for r in check["requirements"] for p in r["problems"]]
    if check["mirrored"]:
        problems.insert(0, "the part is a mirror image of the reference")
    if check["shape_correct"] and not check["orientation_correct"]:
        problems.append("the shape is right, but it is turned compared with the drawing")
    items = "".join(f"<li>{escape(p)}</li>" for p in problems)
    return (f'<ul class="failed">{items}</ul>' if items else "") + (
        f'<p class="soft">Overlap {overlap_text(check["iou"])}</p>'
    )


def _part(run: Path, part: dict, checked: bool = False) -> str:
    folder = run / "parts" / part["id"]
    result, reference = score.load(folder / "result.json"), score.load(folder / "reference.json")
    outcome = result["outcome"] if result else "pending"
    check = score.load(folder / "check.json") if checked else None
    if checked and outcome in ("ok", "pending"):
        outcome = score.verdict(result, check).replace("_", " ")
    css = {"ok": "ok", "correct": "ok", "pending": "pending"}.get(outcome, "failed")
    title = (
        f'<header><h2>{escape(part["id"])}</h2><span class="soft">{escape(part["bucket"])}</span>'
        f'<span class="outcome {css}">{escape(outcome)}</span></header>'
    )
    if not result:
        return f"<article>{title}</article>"

    measured = result["measurements"]
    detail = f'<p class="failed">{escape(result["detail"])}</p>' if result["detail"] else ""
    if result.get("note"):
        detail += f'<p class="soft">{escape(result["note"])}</p>'
    unresolved = "; ".join(result["unresolved"]) or "none"
    tokens = result["usage"].get("output_tokens")
    notes = (
        f"<dl><dt>Unresolved</dt><dd>{escape(unresolved)}</dd>"
        f"<dt>Time</dt><dd>{result['seconds']:.0f} s"
        + (f", {tokens:,} output tokens" if tokens else "")
        + "</dd></dl>"
    )
    drawing = escape(f"parts/{part['id']}/drawing.png")
    reference_files = _links(run, folder, ["reference.py", "reference.step"])
    generated_files = _links(
        run, folder, ["generated.py", "generated.step", "generated.log", "events.jsonl"]
    )
    return f"""<article>{title}<div class="sides">
<section><h3>Drawing</h3><a href="{drawing}"><img loading="lazy" alt="drawing" src="{drawing}"></a>
</section>
<section><h3>Reference</h3>{_views(run, folder, "reference")}{_numbers(reference)}
<p>{reference_files}</p></section>
<section><h3>Generated</h3>{detail}{_check(check)}{_views(run, folder, "generated")}
{_numbers(measured, reference)}{notes}<p>{generated_files}</p></section>
</div></article>"""


def summarise(run: Path) -> str:
    """One line that always counts every part, for example "16 parts · 13 produced …"."""
    parts = json.loads((run / "run.json").read_text())["parts"]
    results = [score.load(run / "parts" / p["id"] / "result.json") for p in parts]
    ok = sum(r is not None and r["outcome"] == "ok" for r in results)
    pending = results.count(None)
    line = f"{len(parts)} parts · {ok} produced a valid solid · {len(parts) - ok - pending} failed"
    return f"{line} · {pending} pending" if pending else line


def _table(head: tuple[str, ...], rows: list[tuple]) -> str:
    cells = "".join(f"<th>{escape(h)}</th>" for h in head)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in row) + "</tr>" for row in rows
    )
    return f"<table><tr>{cells}</tr>{body}</table>"


def _error(found: dict) -> str:
    if not found["parts"]:
        return "none measured"
    return f"{found['median']:.3g} ({found['p90']:.3g}), {found['parts']} parts"


def _eval_summary(t: dict) -> str:
    n, holes, notes = t["parts"], t["holes"], t["with_notes"]
    found, expected = holes["matched"], holes["matched"] + holes["missed"]
    made = holes["matched"] + holes["extra"]
    warning = ""
    if t["unfinished"]:
        warning += (
            f'<p class="failed"><strong>{t["unfinished"]} parts are not fully checked, so this '
            "result is not final.</strong></p>"
        )
    if len(t["checkers"]) > 1:
        warning += (
            '<p class="failed"><strong>Parts were checked by different versions of the checker. '
            "Run <code>vcm eval --rescore</code> on this run.</strong></p>"
        )
    error = t["mean_size_error_mm"]
    cost, speed, mean = t["api_cost_usd"], t["model_seconds"], t["averages"]
    main = [
        ("Shape correct", score.rate(t["shape_correct"], n)),
        ("Shape and orientation correct", score.rate(t["correct"], n)),
        ("Shape correct within 0.1 mm instead of 0.01 mm", score.rate(t["near_miss"], n)),
        ("Valid solid", score.rate(t["valid"], n)),
        ("Script ran and made a shape", score.rate(t["ran"], n)),
    ]
    other = [
        ("Holes right", f"{found} of {expected} in the references"),
        ("Holes made that are right", f"{found} of {made}"),
        ("Mean overlap, counting failures as 0", f"{t['mean_overlap']:.4f}"),
        ("Mean error in overall size", "none measured" if error is None else f"{error:.3f} mm"),
        (
            "Parts where the model noted something unresolved",
            f"{notes['parts']}, of which {notes['shape_correct']} have the right shape",
        ),
        ("Conversion time, including building", f"{t['seconds'] / 60:.0f} min"),
        (
            "Time for one model call",
            f"median {speed['median']:.0f} s, 90% within {speed['p90']:.0f} s"
            if speed["parts"]
            else "not recorded",
        ),
        ("Tokens", f"{t['input_tokens']:,} in, {t['output_tokens']:,} out"),
        ("Cost at API prices", "none, run locally" if cost is None else f"${cost:.2f}"),
    ]
    averages = [
        (label, f"{100 * mean['shape_correct'][k]:.1f}%", f"{100 * mean['correct'][k]:.1f}%")
        for k, label in (("micro", "Every part counts equally"), ("macro", "Every family does"))
    ]
    requirements = [
        (name.replace("_", " ").capitalize(), score.rate(count, n))
        for name, count in t["requirements"].items()
    ]

    def breakdown(groups: dict) -> list[tuple]:
        return [
            (name, score.rate(g["shape_correct"], g["parts"]), f"{g['correct']} of {g['parts']}")
            for name, g in groups.items()
        ]

    shown = {
        "volume_error_percent": "Volume error, %",
        "surface_mean_mm": "Mean distance between surfaces, mm",
        "surface_p95_mm": "Distance 95% of the surface is within, mm",
        "surface_max_mm": "Largest distance found, mm",
    }
    errors = [
        (label, *(_error(t["errors"][which][name]) for which in ("correct_shape", "wrong_shape")))
        for name, label in shown.items()
    ]
    return f"""<h1>Shape correct: {escape(score.rate(t["shape_correct"], n))}</h1>{warning}
<p>A part is correct when every requirement matches the reference model. Failed conversions and
parts without a verdict stay in every total. The range shows how far chance alone could move a
result from this many parts.</p>
{_table(("Result", "Parts"), main)}
{_table(("Requirement", "Parts that pass"), requirements)}
{_table(("Average", "Shape correct", "Orientation too"), averages)}
{_table(("Family", "Shape correct", "Orientation too"), breakdown(t["families"]))}
<p class="soft">With so few parts each, a family's rate only hints at where problems are.</p>
{_table(("Kind of part", "Shape correct", "Orientation too"), breakdown(t["groups"]))}
{_table(("Median error (90% of parts within)", "Right shape", "Wrong shape"), errors)}
{_table(("Also measured", ""), other)}
<p class="soft">Checked by code {escape(", ".join(c[:7] for c in t["checkers"]) or "none")}.</p>"""


SMOKE_NOTE = """<p><strong>"Valid" does not mean "correct".</strong> A valid part is one closed
solid. Nothing here checks its features against the drawing, and matching size and volume can still
hide a wrong feature.</p>"""


def write_report(run: Path) -> Path:
    record = json.loads((run / "run.json").read_text())
    settings, parts = record["settings"], record["parts"]
    kind = record.get("kind", "smoke")
    dirty = " with uncommitted changes" if record["git_dirty"] else ""
    if kind == "eval":
        summary = _eval_summary(score.save(run))

        def order(part: dict) -> int:
            folder = run / "parts" / part["id"]
            files = (score.load(folder / name) for name in ("result.json", "check.json"))
            return score.VERDICTS.index(score.verdict(*files))

        parts = sorted(parts, key=order)
    else:
        summary = f"<h1>{escape(summarise(run))}</h1>{SMOKE_NOTE}"
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VCM {kind} run {escape(run.name)}</title><style>{STYLE}</style></head><body>
{summary}
<p class="soft">Each view is scaled to fit, so compare sizes using the numbers.</p>
<p class="soft">{escape(settings["model"])}, {escape(settings["effort"])} effort, one attempt per
part, no tools. {escape(settings["cli_version"])}. Code {escape(record["git_commit"][:7])}{dirty}.
Run {escape(run.name)}. Drawings: DraftForge v2.0, CC BY 4.0.</p>
{"".join(_part(run, part, kind == "eval") for part in parts)}
</body></html>
"""
    path = run / "report.html"
    path.write_text(page)
    return path
