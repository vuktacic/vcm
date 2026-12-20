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

    import cadquery as cq

    try:
        cq.exporters.export(namespace["result"], f"{out_dir}/model.step")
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
