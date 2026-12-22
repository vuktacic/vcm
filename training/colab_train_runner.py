"""Headless Colab runner for VCM SFT: live HF checkpoint sync, resume, and GGUF export."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path

HF_REPO = os.environ.get("VCM_HF_REPO", "vuktacic/vcm-sft-private")
BRANCH = os.environ.get("VCM_BRANCH", "mvp-3")
BUNDLE = os.environ.get("VCM_BUNDLE", "starter")
CONFIG = os.environ.get("VCM_CONFIG", "qwen35_2b_cloud_bf16.json")
RESUME_CKPT = os.environ.get("VCM_RESUME_CKPT", "").strip()
HF_TOKEN = os.environ["HF_TOKEN"]

WORK = Path("/content/vcm-work")
REPO = Path("/content/vcm")
STAMP = datetime.now().strftime("%Y-%m-%d-%H%M%S")
RUN_NAME = os.environ.get("VCM_RUN_NAME") or f"{STAMP}_{CONFIG.replace('.json', '')}_{BUNDLE}"
OUT = WORK / "runs" / RUN_NAME
OUT.mkdir(parents=True, exist_ok=True)


def run(cmd: list[str], *, env: dict | None = None, log_file: Path | None = None) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    log_fh = log_file.open("a") if log_file else None
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if log_fh:
                log_fh.write(line)
                log_fh.flush()
    finally:
        if log_fh:
            log_fh.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"command failed ({rc}): {' '.join(cmd)}")


def upload_folder(
    local_dir: Path, path_in_repo: str, ignore_patterns: list[str] | None = None
) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=HF_TOKEN)
    api.upload_folder(
        repo_id=HF_REPO,
        repo_type="dataset",
        folder_path=str(local_dir),
        path_in_repo=path_in_repo,
        ignore_patterns=ignore_patterns or [],
    )
    print(f"\n[vcm] uploaded {local_dir} -> {HF_REPO}/{path_in_repo}", flush=True)


def ensure_mmproj(export_dir: Path, env: dict[str, str], log_file: Path) -> None:
    """Fallback: if Unsloth omitted mmproj*.gguf, build it from merged_16bit via llama.cpp."""
    mmprojs = list(export_dir.glob("*mmproj*.gguf"))
    if mmprojs:
        print(f"[vcm] mmproj already present: {mmprojs[0].name}", flush=True)
        return

    merged_dir = export_dir / "merged_16bit"
    if not merged_dir.is_dir():
        print("[vcm] merged_16bit dir missing; cannot build mmproj fallback", flush=True)
        return

    candidates = [
        Path("/content/llama.cpp/convert_hf_to_gguf.py"),
        Path("llama.cpp/convert_hf_to_gguf.py"),
        WORK / "llama.cpp" / "convert_hf_to_gguf.py",
    ]
    converter = next((p for p in candidates if p.is_file()), None)
    if converter is None:
        llama_dir = WORK / "llama.cpp"
        if not llama_dir.exists():
            run(
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    "https://github.com/ggml-org/llama.cpp.git",
                    str(llama_dir),
                ],
                log_file=log_file,
            )
        converter = llama_dir / "convert_hf_to_gguf.py"

    mmproj_out = export_dir / "mmproj-F16.gguf"
    run(
        [
            sys.executable,
            str(converter),
            "--mmproj",
            "--outtype",
            "f16",
            "--outfile",
            str(mmproj_out),
            str(merged_dir),
        ],
        env=env,
        log_file=log_file,
    )

    run(
        [
            sys.executable,
            "-c",
            (
                "import hashlib, json; from pathlib import Path; from vcm import sft_ollama; "
                f"out = Path({str(export_dir)!r}); "
                "model_gguf, mmproj_gguf = sft_ollama.find_gguf_files(out); "
                "sft_ollama.write_modelfile(out, require_mmproj=True); "
                "info_p = out / 'export_info.json'; "
                "info = json.loads(info_p.read_text()) if info_p.exists() else {}; "
                "info['mmproj_gguf'] = mmproj_gguf.name; "
                "info['mmproj_gguf_sha256'] = "
                "hashlib.file_digest(mmproj_gguf.open('rb'), 'sha256').hexdigest(); "
                "info['modelfile_written'] = True; "
                "info['warning'] = ''; "
                "info_p.write_text(json.dumps(info, indent=2) + '\\n'); "
                "print('[vcm] Modelfile updated with mmproj:', mmproj_gguf.name)"
            ),
        ],
        env=env,
        log_file=log_file,
    )


def main() -> None:
    log_file = OUT / "train.log"
    adapter_uploaded = False
    try:
        print(f"[vcm] RUN_NAME={RUN_NAME}", flush=True)
        run(["nvidia-smi"], log_file=log_file)
        run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "sentencepiece",
                "protobuf",
                "einops",
                "datasets>=3.4.1,<5.0.0",
                "huggingface_hub>=0.34.0",
                "msgspec",
                "json5>=0.9.25",
                "structlog>=24.1.0",
                "tyro",
                "gguf",
            ]
        )
        run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--no-deps",
                "unsloth_zoo",
                "bitsandbytes",
                "accelerate",
                "peft",
                "triton",
                "unsloth",
                "fla-core",
                "flash-linear-attention",
            ]
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--no-deps",
                "--only-binary=:all:",
                "causal-conv1d",
            ],
            check=False,
        )
        run([sys.executable, "-m", "pip", "install", "-q", "transformers>=5.6.2,<6"])
        run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "trl==0.22.2"])

        freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
        (OUT / "requirements-freeze.txt").write_text(freeze)

        from huggingface_hub import hf_hub_download, snapshot_download

        bundle_repo = hf_hub_download(
            repo_id=HF_REPO,
            repo_type="dataset",
            filename="vcm-mvp3.bundle",
            token=HF_TOKEN,
        )
        data_root = Path(
            snapshot_download(
                repo_id=HF_REPO,
                repo_type="dataset",
                allow_patterns=[f"datasets/{BUNDLE}/*"],
                local_dir=str(WORK / "hf_cache"),
                token=HF_TOKEN,
            )
        )
        dataset_dir = data_root / "datasets" / BUNDLE

        resume_dir: Path | None = None
        if RESUME_CKPT:
            print(
                f"[vcm] Downloading resume checkpoint {RESUME_CKPT} from {HF_REPO}...",
                flush=True,
            )
            resume_root = Path(
                snapshot_download(
                    repo_id=HF_REPO,
                    repo_type="dataset",
                    allow_patterns=[f"{RESUME_CKPT}/*"],
                    local_dir=str(WORK / "hf_resume"),
                    token=HF_TOKEN,
                )
            )
            resume_dir = resume_root / RESUME_CKPT
            if not resume_dir.is_dir():
                raise RuntimeError(f"resume checkpoint not found at {resume_dir}")

        if REPO.exists():
            run(["rm", "-rf", str(REPO)])
        run(["git", "clone", "-b", BRANCH, bundle_repo, str(REPO)], log_file=log_file)
        run(["git", "-C", str(REPO), "log", "-n", "1", "--oneline"], log_file=log_file)

        env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
        cfg_path = REPO / "training" / "configs" / CONFIG

        # 1. Dry-run preflight
        run(
            [
                sys.executable,
                str(REPO / "training" / "train_sft.py"),
                "--config",
                str(cfg_path),
                "--dataset",
                str(dataset_dir),
                "--out",
                str(OUT),
                "--dry-run",
            ],
            env=env,
            log_file=log_file,
        )

        # 2. Full training run with live background checkpoint sync to HF
        stop_sync = threading.Event()
        synced_ckpts: set[str] = set()

        def _ckpt_sync_loop() -> None:
            ckpt_root = OUT / "checkpoints"
            while not stop_sync.wait(30.0):
                if not ckpt_root.is_dir():
                    continue
                for ckpt in sorted(ckpt_root.glob("checkpoint-*")):
                    if not ckpt.is_dir() or ckpt.name in synced_ckpts:
                        continue
                    # trainer_state.json is written last when a HF Trainer checkpoint completes.
                    if not (ckpt / "trainer_state.json").is_file():
                        continue
                    try:
                        upload_folder(ckpt, f"runs/{RUN_NAME}/checkpoints/{ckpt.name}")
                        synced_ckpts.add(ckpt.name)
                    except Exception as sync_err:
                        print(
                            f"[vcm] background checkpoint sync failed for {ckpt.name}: {sync_err}",
                            flush=True,
                        )

        train_cmd = [
            sys.executable,
            str(REPO / "training" / "train_sft.py"),
            "--config",
            str(cfg_path),
            "--dataset",
            str(dataset_dir),
            "--out",
            str(OUT),
        ]
        if resume_dir is not None:
            train_cmd.extend(["--resume-from-checkpoint", str(resume_dir)])

        sync_thread = threading.Thread(target=_ckpt_sync_loop, daemon=True)
        sync_thread.start()
        try:
            run(train_cmd, env=env, log_file=log_file)
        finally:
            stop_sync.set()
            sync_thread.join(timeout=15.0)

        # 3. Upload trained LoRA adapter + metrics/logs immediately BEFORE GGUF export
        upload_folder(
            OUT,
            f"runs/{RUN_NAME}",
            ignore_patterns=["checkpoints/*", "export/*"],
        )
        adapter_uploaded = True

        # 4. Export GGUF + mmproj + Modelfile
        export_dir = OUT / "export"
        try:
            run(
                [
                    sys.executable,
                    str(REPO / "training" / "export_gguf.py"),
                    "--train-run",
                    str(OUT / "train_run.json"),
                    "--out",
                    str(export_dir),
                    "--save-merged-16bit",
                ],
                env=env,
                log_file=log_file,
            )
            ensure_mmproj(export_dir, env, log_file)
            upload_folder(
                export_dir,
                f"runs/{RUN_NAME}/export",
                ignore_patterns=["merged_16bit/*", "merged_16bit/**"],
            )
        except Exception as exp_err:
            err_msg = (
                f"\n[vcm] export_gguf failed (adapter is safely uploaded): {exp_err}\n"
                f"{traceback.format_exc()}"
            )
            print(err_msg, flush=True)
            with log_file.open("a") as fh:
                fh.write(err_msg)
    finally:
        try:
            if not adapter_uploaded:
                ckpt_root = OUT / "checkpoints"
                if ckpt_root.is_dir():
                    ckpts = sorted(
                        (p for p in ckpt_root.glob("checkpoint-*") if p.is_dir()),
                        key=lambda p: (
                            int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1
                        ),
                    )
                    if ckpts:
                        upload_folder(
                            ckpts[-1],
                            f"runs/{RUN_NAME}/checkpoints/{ckpts[-1].name}",
                        )
            ignore = (
                ["checkpoints/*", "export/*", "export_gguf/*"]
                if not adapter_uploaded
                else ["checkpoints/*", "adapter/*", "export/*", "export_gguf/*"]
            )
            upload_folder(OUT, f"runs/{RUN_NAME}", ignore_patterns=ignore)
        except Exception as err:
            print(f"\n[vcm] final log upload failed: {err}", flush=True)


if __name__ == "__main__":
    main()
