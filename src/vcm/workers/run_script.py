"""Sandbox A: run an untrusted CadQuery script and export its `result` as STEP.

Usage: run_script.py SCRIPT OUT_DIR
Exit codes: 0 STEP written, 10 script raised, 11 no usable `result`, 12 out of memory.
"""

import runpy
import sys
import traceback

SCRIPT_RAISED = 10
NO_RESULT = 11
OUT_OF_MEMORY = 12


SAME = 1e-5  # relative change in volume or area that counts as unchanged
WARNING = "the STEP file differs from the part the script made"


def save(result, out_dir: str) -> None:
    """Write model.step, and model.brep as an exact copy for checking.

    OpenCascade can bring a sphere back from STEP as its wrong half when something joins its side.
    Leaving out the edges' flat copies often avoids that, so read the file back to find out.
    """
    import cadquery as cq

    shapes = result.vals() if isinstance(result, cq.Workplane) else [result]
    shapes = [shape for shape in shapes if isinstance(shape, cq.Shape)]
    if shapes:
        cq.Compound.makeCompound(shapes).exportBrep(f"{out_dir}/model.brep")

    def size(shapes: list) -> tuple[float, float]:
        solids = [solid for shape in shapes for solid in shape.Solids()]
        return sum(s.Volume() for s in solids), sum(s.Area() for s in solids)

    made, errors = size(shapes), {}
    for flat_copies in (False, True):
        path = f"{out_dir}/model.step"
        cq.exporters.export(result, path, opt={"write_pcurves": flat_copies})
        read = size(cq.importers.importStep(path).vals())
        errors[flat_copies] = max(
            abs(a - b) / max(abs(a), 1e-9) for a, b in zip(made, read, strict=True)
        )
        if errors[flat_copies] <= SAME:
            return
    cq.exporters.export(result, path, opt={"write_pcurves": min(errors, key=errors.get)})
    print(f"{WARNING}: volume or area is off by {100 * min(errors.values()):.3g}%")


def main() -> int:
    script, out_dir = sys.argv[1:]
    open(f"{out_dir}/.started", "w").close()
    try:
        namespace = runpy.run_path(script, run_name="__main__")
    except MemoryError:
        traceback.print_exc()
        return OUT_OF_MEMORY
    except BaseException:  # includes SystemExit: a script must not choose our exit code
        traceback.print_exc()
        return SCRIPT_RAISED

    if "result" not in namespace:
        print("the script did not define `result`", file=sys.stderr)
        return NO_RESULT

    try:
        save(namespace["result"], out_dir)
    except MemoryError:
        traceback.print_exc()
        return OUT_OF_MEMORY
    except Exception:
        traceback.print_exc()
        print("`result` could not be exported as STEP", file=sys.stderr)
        return NO_RESULT
    return 0


if __name__ == "__main__":
    sys.exit(main())
