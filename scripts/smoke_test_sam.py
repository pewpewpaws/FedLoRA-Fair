#!/usr/bin/env python3
"""Reproducible SAM ViT-B smoke test for FedLoRA-Fair (Day 1).

Runs a minimal forward inference pass on synthetic input using the official
Meta SAM ViT-B pretrained checkpoint (``sam_vit_b_01ec64.pth``). Performs no
training, no tuning, and touches no real or test dataset files.

Always writes one immutable JSON run log following ``docs/shared/run_log_spec.md`` to
``experiments/smoke_tests/<run_id>.json`` — including on failure.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import shlex
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

DEFAULT_CHECKPOINT_URL = (
    "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
)
DEFAULT_CHECKPOINT_PATH = (
    Path.home() / ".cache" / "fedlora_fair" / "sam_vit_b_01ec64.pth"
)
DEFAULT_OUTPUT_DIR = Path("experiments/smoke_tests")
VRAM_LIMIT_MB = 8192
MAX_PRE_DAY7_DURATION_SEC = 900


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a minimal SAM ViT-B smoke test on synthetic input and log JSON."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help=(
            "Path to sam_vit_b_01ec64.pth outside git "
            f"(default: {DEFAULT_CHECKPOINT_PATH})."
        ),
    )
    parser.add_argument(
        "--checkpoint-url",
        type=str,
        default=DEFAULT_CHECKPOINT_URL,
        help="Official Meta SAM ViT-B checkpoint download URL.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the official SAM ViT-B checkpoint if missing.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Device to run inference on (default: auto).",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=1024,
        help="Height and width of the synthetic RGB image (default: 1024).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Fixed random seed (default: 0).",
    )
    parser.add_argument(
        "--day",
        type=int,
        default=1,
        help="Project day integer in [1, 14] (default: 1).",
    )
    parser.add_argument(
        "--owner",
        type=str,
        default="I3",
        help="Owner code in {I1, I2, I3, I4} (default: I3).",
    )
    parser.add_argument(
        "--platform",
        type=str,
        default=None,
        help="Platform label for hardware.platform (auto-detected if omitted).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for immutable run log JSON (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--max-duration-sec",
        type=float,
        default=MAX_PRE_DAY7_DURATION_SEC,
        help=f"Maximum allowed wall-clock runtime in seconds (default: {MAX_PRE_DAY7_DURATION_SEC}).",
    )
    parser.add_argument(
        "--allow-random-init",
        action="store_true",
        help=(
            "Explicitly allow uninitialized weights (ONLY for offline local CPU code checks; "
            "never use for the official pretrained smoke-test log)."
        ),
    )
    return parser.parse_args(argv)


def _run_git(args: list[str], cwd: Path) -> Optional[str]:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if completed.returncode != 0:
            return None
        return completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def get_git_info(repo_root: Path) -> tuple[str, bool]:
    commit = _run_git(["rev-parse", "HEAD"], repo_root) or "0000000"
    status_out = _run_git(["status", "--porcelain"], repo_root)
    dirty = bool(status_out) if status_out is not None else True
    return commit.lower(), dirty


def get_pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def detect_platform(gpu_name: str, is_cuda: bool) -> str:
    in_colab = bool(os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"))
    if in_colab:
        low = gpu_name.lower()
        if "t4" in low:
            return "colab_t4"
        if "l4" in low:
            return "colab_l4"
        if "a100" in low:
            return "colab_a100"
        if "v100" in low:
            return "colab_v100"
        return "colab_cuda" if is_cuda else "colab_cpu"
    return "local"


def build_command_string() -> str:
    exe_name = Path(sys.executable).name or "python3"
    if exe_name.lower() in {"python.exe", "python"}:
        exe_name = "python3"
    parts = [exe_name, *sys.argv]
    return " ".join(shlex.quote(p) for p in parts)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_inside_repo(path: Path, repo_root: Path) -> bool:
    try:
        path.resolve().relative_to(repo_root.resolve())
        return True
    except ValueError:
        return False


def download_checkpoint(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading SAM ViT-B checkpoint from {url} -> {dest}")
    try:
        with urllib.request.urlopen(url, timeout=120) as resp, tmp_path.open("wb") as out:
            total_hdr = resp.headers.get("Content-Length")
            total = int(total_hdr) if total_hdr and total_hdr.isdigit() else 0
            downloaded = 0
            last_report = time.perf_counter()
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                now = time.perf_counter()
                if now - last_report >= 5.0:
                    if total > 0:
                        pct = (downloaded / total) * 100.0
                        print(f"  downloaded {downloaded / (1024**2):.1f} / {total / (1024**2):.1f} MB ({pct:.1f}%)")
                    else:
                        print(f"  downloaded {downloaded / (1024**2):.1f} MB")
                    last_report = now
        if downloaded == 0:
            raise RuntimeError("Downloaded checkpoint file is empty (0 bytes).")
        tmp_path.replace(dest)
        print(f"Download complete: {dest} ({downloaded / (1024**2):.1f} MB)")
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def check_budget(start_time: float, max_duration_sec: float, stage: str) -> None:
    elapsed = time.perf_counter() - start_time
    if elapsed > max_duration_sec:
        raise TimeoutError(
            f"Exceeded max duration ({max_duration_sec:.1f}s) at stage '{stage}' "
            f"(elapsed {elapsed:.2f}s)."
        )


def collect_env_summary(torch_mod: Any) -> str:
    cuda_ver = getattr(torch_mod.version, "cuda", None) if torch_mod is not None else None
    parts = [
        f"python={platform.python_version()}",
        f"torch={get_pkg_version('torch')}",
        f"torchvision={get_pkg_version('torchvision')}",
        f"cuda={cuda_ver}",
        f"segment_anything={get_pkg_version('segment_anything')}",
        f"peft={get_pkg_version('peft')}",
        f"numpy={get_pkg_version('numpy')}",
        f"pillow={get_pkg_version('Pillow')}",
    ]
    return ", ".join(parts)


def make_run_id(day: int, seed: int) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"d{day:02d}-smoke-none-s{seed}-{ts}"


def write_run_log(output_dir: Path, payload: dict[str, Any]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / f"{payload['run_id']}.json"
    if log_path.exists():
        # Ensure immutability: never overwrite an existing run log.
        suffix = 1
        while True:
            candidate_id = f"{payload['run_id']}-{suffix:02d}"
            candidate_path = output_dir / f"{candidate_id}.json"
            if not candidate_path.exists():
                payload["run_id"] = candidate_id
                log_path = candidate_path
                break
            suffix += 1
    log_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return log_path


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    start_time = time.perf_counter()
    repo_root = Path(__file__).resolve().parent.parent

    if not (1 <= args.day <= 14):
        raise SystemExit("--day must be in [1, 14]")
    if args.seed < 0:
        raise SystemExit("--seed must be >= 0")
    if args.image_size < 64:
        raise SystemExit("--image-size must be >= 64")
    if args.max_duration_sec <= 0:
        raise SystemExit("--max-duration-sec must be > 0")
    if args.day < 7 and args.max_duration_sec > MAX_PRE_DAY7_DURATION_SEC:
        raise SystemExit(
            f"--max-duration-sec cannot exceed {MAX_PRE_DAY7_DURATION_SEC}s before Day 7"
        )

    git_commit, git_dirty = get_git_info(repo_root)
    run_id = make_run_id(args.day, args.seed)
    command_str = build_command_string()

    status = "failed"
    error_msg: Optional[str] = None
    gpu_name = "UNKNOWN"
    peak_vram_mb: Optional[float] = None
    peak_reserved_mb: Optional[float] = None
    platform_label = args.platform or "local"
    extra_notes: list[str] = []
    torch_mod: Any = None
    checkpoint_path = args.checkpoint.expanduser()

    try:
        # 1. Seed Python RNG early
        random.seed(args.seed)

        # 2. Import core ML dependencies
        import numpy as np
        import torch
        from segment_anything import SamPredictor, sam_model_registry

        torch_mod = torch
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

        # 3. Resolve execution device
        cuda_available = bool(torch.cuda.is_available())
        if args.device == "cuda":
            if not cuda_available:
                raise RuntimeError("CUDA requested (--device cuda) but no CUDA GPU is available.")
            device = "cuda"
        elif args.device == "cpu":
            device = "cpu"
        else:
            device = "cuda" if cuda_available else "cpu"

        if device == "cuda":
            torch.cuda.manual_seed_all(args.seed)
            gpu_name = torch.cuda.get_device_name(0)
            total_vram_mb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
            extra_notes.append(f"total_vram_mb={total_vram_mb:.1f}")
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        else:
            proc = platform.processor() or platform.machine() or "unknown"
            gpu_name = f"CPU ({proc})"

        platform_label = args.platform or detect_platform(gpu_name, device == "cuda")
        extra_notes.append(f"device={device}")

        # 4. Prepare checkpoint (outside git)
        if args.allow_random_init:
            ckpt_arg = None
            extra_notes.append(
                "weights=UNINITIALIZED_RANDOM_INIT (local code-path check only; not official pretrained)"
            )
        else:
            if is_inside_repo(checkpoint_path, repo_root):
                extra_notes.append(
                    "warning=checkpoint_path_inside_repo_dir_ensure_gitignored"
                )
            if not checkpoint_path.exists():
                if args.download:
                    download_checkpoint(args.checkpoint_url, checkpoint_path)
                else:
                    raise FileNotFoundError(
                        f"SAM ViT-B checkpoint not found at {checkpoint_path}. "
                        "Pass --download or download sam_vit_b_01ec64.pth outside git."
                    )
            check_budget(start_time, args.max_duration_sec, "checkpoint_ready")
            ckpt_size_mb = checkpoint_path.stat().st_size / (1024 ** 2)
            ckpt_sha256 = sha256_file(checkpoint_path)
            extra_notes.append(
                f"checkpoint={checkpoint_path.name} ({ckpt_size_mb:.1f} MB, sha256={ckpt_sha256})"
            )
            ckpt_arg = str(checkpoint_path)

        # 5. Load SAM ViT-B and move to target device
        print(f"Loading SAM ViT-B on device={device} (seed={args.seed})...")
        sam = sam_model_registry["vit_b"](checkpoint=ckpt_arg)
        sam.to(device=device)
        sam.eval()
        param_count = sum(p.numel() for p in sam.parameters())
        extra_notes.append(f"model=sam_vit_b, params={param_count}")
        check_budget(start_time, args.max_duration_sec, "model_loaded")

        # 6. Verify PEFT imports cleanly (no training or adapter attachment during smoke test)
        import peft  # noqa: F401

        # 7. Create deterministic synthetic RGB image & point prompt (no real/test data)
        rng = np.random.default_rng(args.seed)
        image = rng.integers(
            0, 256, size=(args.image_size, args.image_size, 3), dtype=np.uint8
        )
        point_coords = np.array(
            [[args.image_size // 2, args.image_size // 2]], dtype=np.float32
        )
        point_labels = np.array([1], dtype=np.int32)
        extra_notes.append(
            f"synthetic_input={args.image_size}x{args.image_size}x3 uint8, 1 foreground point"
        )

        # 8. Minimal inference (no training, no tuning)
        predictor = SamPredictor(sam)
        with torch.inference_mode():
            predictor.set_image(image)
            if device == "cuda":
                torch.cuda.synchronize()
            check_budget(start_time, args.max_duration_sec, "image_encoded")

            masks, scores, _ = predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                multimask_output=True,
            )
            if device == "cuda":
                torch.cuda.synchronize()
            check_budget(start_time, args.max_duration_sec, "mask_predicted")

        # 9. Sanity check outputs
        if masks is None or masks.ndim != 3 or masks.shape[0] != 3:
            raise RuntimeError(f"Unexpected masks shape: {getattr(masks, 'shape', None)}")
        if scores is None or len(scores) != 3 or not bool(np.all(np.isfinite(scores))):
            raise RuntimeError(f"Invalid prediction scores: {scores}")

        extra_notes.append(
            f"masks_shape={list(masks.shape)}, scores={[round(float(s), 4) for s in scores]}"
        )

        if device == "cuda":
            peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
            peak_reserved_mb = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 2)
            extra_notes.append(f"peak_reserved_vram_mb={peak_reserved_mb}")
            if peak_vram_mb > VRAM_LIMIT_MB:
                extra_notes.append(
                    f"vram_warning=exceeds_{VRAM_LIMIT_MB}MB_target"
                )

        # Final wall-clock budget check
        check_budget(start_time, args.max_duration_sec, "complete")
        status = "ok"
        error_msg = None
        print(
            f"Smoke test PASSED | device={device} | gpu={gpu_name} | "
            f"peak_vram_mb={peak_vram_mb} | masks={list(masks.shape)}"
        )

    except Exception as exc:
        status = "failed"
        error_msg = f"{type(exc).__name__}: {exc}"
        if torch_mod is not None and bool(torch_mod.cuda.is_available()):
            try:
                peak_vram_mb = round(
                    torch_mod.cuda.max_memory_allocated() / (1024 ** 2), 2
                )
                peak_reserved_mb = round(
                    torch_mod.cuda.max_memory_reserved() / (1024 ** 2), 2
                )
                extra_notes.append(f"peak_reserved_vram_mb={peak_reserved_mb}")
            except Exception:
                pass
        print(f"Smoke test FAILED | {error_msg}", file=sys.stderr)

    duration_sec = round(time.perf_counter() - start_time, 3)
    env_summary = collect_env_summary(torch_mod)
    notes = "; ".join([*extra_notes, f"env: {env_summary}"])

    payload: dict[str, Any] = {
        "run_id": run_id,
        "day": args.day,
        "owner": args.owner,
        "status": status,
        "error": error_msg,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "method": "smoke",
        "aggregation": "none",
        "weighting_params": {},
        "seed": args.seed,
        "sites": ["SYNTHETIC"],
        "budget": {
            "rounds": 0,
            "local_epochs": 0,
            "batch_size": 1,
            "max_steps": 1,
        },
        "split_version": "smoke-only",
        "is_test_eval": False,
        "hardware": {
            "gpu_name": gpu_name,
            "vram_limit_mb": VRAM_LIMIT_MB,
            "peak_vram_mb": peak_vram_mb,
            "platform": platform_label,
        },
        "duration_sec": duration_sec,
        "per_site_dice": None,
        "avg_dice": None,
        "worst_site_dice": None,
        "artifact_paths": [],
        "command": command_str,
        "notes": notes,
    }

    log_path = write_run_log(args.output_dir, payload)
    print(f"Run log written: {log_path} (status={status}, duration_sec={duration_sec})")
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
