"""Static side-by-side HTML report, built only from the files in a run folder."""

import json
from html import escape
from pathlib import Path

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
.differs { color: #8a5300; font-weight: 600; }
"""


def _load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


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


def _part(run: Path, part: dict) -> str:
    folder = run / "parts" / part["id"]
    result, reference = _load(folder / "result.json"), _load(folder / "reference.json")
    outcome = result["outcome"] if result else "pending"
    css = outcome if outcome in ("ok", "pending") else "failed"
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
<section><h3>Generated</h3>{detail}{_views(run, folder, "generated")}
{_numbers(measured, reference)}{notes}<p>{generated_files}</p></section>
</div></article>"""


def summarise(run: Path) -> str:
    """One line that always counts every part, for example "16 parts · 13 produced …"."""
    parts = json.loads((run / "run.json").read_text())["parts"]
    results = [_load(run / "parts" / p["id"] / "result.json") for p in parts]
    ok = sum(r is not None and r["outcome"] == "ok" for r in results)
    pending = results.count(None)
    line = f"{len(parts)} parts · {ok} produced a valid solid · {len(parts) - ok - pending} failed"
    return f"{line} · {pending} pending" if pending else line


def write_report(run: Path) -> Path:
    record = json.loads((run / "run.json").read_text())
    settings = record["settings"]
    dirty = " with uncommitted changes" if record["git_dirty"] else ""
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VCM smoke run {escape(run.name)}</title><style>{STYLE}</style></head><body>
<h1>{escape(summarise(run))}</h1>
<p><strong>"Valid" does not mean "correct".</strong> A valid part is one closed solid. Nothing here
checks its features against the drawing, and matching size and volume can still hide a wrong
feature.</p>
<p class="soft">Each view is scaled to fit, so compare sizes using the numbers.</p>
<p class="soft">{escape(settings["model"])}, {escape(settings["effort"])} effort, one attempt per
part, no tools. {escape(settings["cli_version"])}. Code {escape(record["git_commit"][:7])}{dirty}.
Run {escape(run.name)}. Drawings: DraftForge v2.0, CC BY 4.0.</p>
{"".join(_part(run, part) for part in record["parts"])}
</body></html>
"""
    path = run / "report.html"
    path.write_text(page)
    return path
