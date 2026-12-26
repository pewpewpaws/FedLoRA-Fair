#!/usr/bin/env python3
"""One synthetic SAM ViT-B + LoRA optimizer step for FedLoRA-Fair (Day 3).

Injects a single LoRA adapter on ``image_encoder.blocks.11.attn.qkv`` using
PEFT, verifies trainable adapter parameters vs. frozen base parameters, runs
one synthetic forward/backward/AdamW step on CUDA under an 8192 MB cap, and
always writes one immutable JSON run log following ``docs/shared/run_log_spec.md``.

Must be run from a clean Git checkout. Performs no hyperparameter tuning and
uses no real or test dataset files.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata as md
import json
import os
import platform
import random
import shlex
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Optional

TARGET = "blocks.11.attn.qkv"
SEED = 0
LIMIT_MB = 8192
MAX_PRE_DAY7_DURATION_SEC = 900
DEFAULT_TIMEOUT_SEC = 870
LORA_RANK = 4
LORA_ALPHA = 4
LORA_DROPOUT = 0.0
LEARNING_RATE = 1e-4

VERSION_PACKAGES = (
    "torch",
    "torchvision",
    "segment-anything",
    "peft",
    "transformers",
    "accelerate",
    "safetensors",
    "huggingface-hub",
    "numpy",
    "Pillow",
    "PyYAML",
)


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
        return md.version(name)
    except md.PackageNotFoundError:
        return "not-installed"


def collect_versions() -> dict[str, Any]:
    versions: dict[str, Any] = {"python": platform.python_version()}
    for name in VERSION_PACKAGES:
        versions[name] = get_pkg_version(name)
    try:
        source = md.distribution("segment-anything").read_text("direct_url.json")
        if source:
            commit_id = json.loads(source).get("vcs_info", {}).get("commit_id")
            if commit_id:
                versions["sam_revision"] = commit_id
    except (md.PackageNotFoundError, json.JSONDecodeError, OSError):
        pass
    return versions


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
    argv = getattr(sys, "orig_argv", None) or [sys.executable, *sys.argv]
    return shlex.join(argv)


def unique_log_path(output_dir: Path, run_id: str) -> tuple[str, Path]:
    log_path = output_dir / f"{run_id}.json"
    if not log_path.exists():
        return run_id, log_path
    suffix = 1
    while True:
        candidate_id = f"{run_id}-{suffix:02d}"
        candidate_path = output_dir / f"{candidate_id}.json"
        if not candidate_path.exists():
            return candidate_id, candidate_path
        suffix += 1


def worker(checkpoint: Path, progress: Path) -> None:
    info: dict[str, Any] = {}
    tmp = progress.with_suffix(".tmp")

    def update(**items: Any) -> None:
        info.update(items)
        tmp.write_text(json.dumps(info, allow_nan=False), encoding="utf-8")
        tmp.replace(progress)

    update(versions=collect_versions())

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Select a GPU runtime.")

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.cuda.reset_peak_memory_stats()

    gpu_name = torch.cuda.get_device_name(0)
    total_bytes = torch.cuda.get_device_properties(0).total_memory
    total_vram_mb = round(total_bytes / (2 ** 20), 2)
    update(gpu=gpu_name, cuda=torch.version.cuda, total_vram_mb=total_vram_mb)

    mem_fraction = min(1.0, ((LIMIT_MB - 1) * (2 ** 20)) / total_bytes)
    torch.cuda.set_per_process_memory_fraction(mem_fraction)

    try:
        from peft import LoraConfig, inject_adapter_in_model
        from segment_anything import sam_model_registry

        with checkpoint.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        update(checkpoint=checkpoint.name, checkpoint_sha256=digest)

        # Load the official SAM ViT-B checkpoint downloaded outside Git.
        model = sam_model_registry["vit_b"]()
        state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        model.requires_grad_(False)

        cfg = LoraConfig(
            r=LORA_RANK,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            target_modules=[TARGET],
        )
        inject_adapter_in_model(cfg, model.image_encoder)
        model.cuda().train()

        train = {k: v for k, v in model.named_parameters() if v.requires_grad}
        expected = {
            f"image_encoder.{TARGET}.lora_{side}.default.weight" for side in ("A", "B")
        }
        if set(train) != expected:
            raise RuntimeError(f"Unexpected trainable weights: {sorted(train)}")

        update(
            trainable=sum(v.numel() for v in train.values()),
            total=sum(v.numel() for v in model.parameters()),
            names=sorted(train),
        )

        base = [(p, p._version) for p in model.parameters() if not p.requires_grad]
        before = {k: v.detach().clone() for k, v in train.items()}

        opt = torch.optim.AdamW(train.values(), lr=LEARNING_RATE, weight_decay=0.0)
        opt.zero_grad(set_to_none=True)

        image = torch.rand(1, 3, 1024, 1024, device="cuda") * 255
        image[:, :, 320:704, 320:704] = 220
        points = (
            torch.tensor([[[512.0, 512.0]]], device="cuda"),
            torch.ones((1, 1), dtype=torch.long, device="cuda"),
        )

        # SAM's high-level SamPredictor disables gradients; call submodules directly.
        features = model.image_encoder(model.preprocess(image))
        sparse, dense = model.prompt_encoder(points=points, boxes=None, masks=None)
        logits, _ = model.mask_decoder(
            image_embeddings=features,
            image_pe=model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
        )

        target = torch.zeros_like(logits)
        target[:, :, 80:176, 80:176] = 1
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite loss")

        loss.backward()
        if any(
            p.grad is None or not torch.isfinite(p.grad).all().item()
            for p in train.values()
        ):
            raise RuntimeError("Missing or non-finite adapter gradient")

        grad_norms = {
            k: round(p.grad.float().norm().item(), 10) for k, p in sorted(train.items())
        }
        norm = sum(p.grad.float().square().sum().item() for p in train.values()) ** 0.5
        if not 0 < norm < float("inf"):
            raise RuntimeError("No finite nonzero adapter gradient")

        opt.step()
        torch.cuda.synchronize()

        if any(not torch.isfinite(v).all().item() for v in train.values()):
            raise RuntimeError("Non-finite adapter parameter after step")

        changed = sorted(k for k, v in train.items() if not torch.equal(before[k], v))
        unchanged = sorted(k for k, v in train.items() if torch.equal(before[k], v))
        frozen = all(p.grad is None and p._version == old for p, old in base)

        update(
            logits_shape=list(logits.shape),
            loss=round(loss.item(), 8),
            grad_norm=round(norm, 10),
            grad_norms=grad_norms,
            updated=changed,
            unchanged=unchanged,
            frozen_unchanged=frozen,
        )
        if not changed or not frozen:
            raise RuntimeError("LoRA update or frozen-weight check failed")
    finally:
        update(
            peak=round(torch.cuda.max_memory_allocated() / (2 ** 20), 2),
            reserved=round(torch.cuda.max_memory_reserved() / (2 ** 20), 2),
        )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/smoke_tests"))
    parser.add_argument("--platform", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.worker:
        worker(args.checkpoint, args.worker)
        return 0

    start = time.monotonic()
    repo_root = Path(__file__).resolve().parent.parent
    git_commit, git_dirty = get_git_info(repo_root)
    base_rid = dt.datetime.now(dt.timezone.utc).strftime(
        f"d03-smoke-none-s{SEED}-%Y%m%d-%H%M%S"
    )
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    rid, log_path = unique_log_path(out, base_rid)
    progress = out / f".{rid}.progress"
    progress_tmp = progress.with_suffix(".tmp")

    data: dict[str, Any] = {
        "run_id": rid,
        "day": 3,
        "owner": "I3",
        "status": "failed",
        "error": None,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "method": "smoke",
        "aggregation": "none",
        "weighting_params": {},
        "seed": SEED,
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
            "gpu_name": "UNKNOWN",
            "vram_limit_mb": LIMIT_MB,
            "peak_vram_mb": None,
            "platform": args.platform or "local",
        },
        "duration_sec": 0.0,
        "per_site_dice": None,
        "avg_dice": None,
        "worst_site_dice": None,
        "artifact_paths": [],
        "command": build_command_string(),
        "notes": "",
    }

    try:
        if data["git_dirty"]:
            raise RuntimeError("Use a clean implementation commit")
        if not args.checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

        timeout_sec = max(
            1,
            min(
                DEFAULT_TIMEOUT_SEC,
                int(os.environ.get("SMOKE_TIMEOUT", str(DEFAULT_TIMEOUT_SEC))),
            ),
        )
        worker_cmd = [sys.executable, *sys.argv, "--worker", str(progress)]
        res = subprocess.run(
            worker_cmd,
            timeout=timeout_sec,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.stdout:
            print(res.stdout, end="")
        if res.returncode != 0:
            if res.stderr:
                print(res.stderr, file=sys.stderr, end="")
            lines = res.stderr.strip().splitlines()
            raise RuntimeError(lines[-1] if lines else f"Worker exit {res.returncode}")
        data["status"] = "ok"
    except Exception as exc:
        data["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        details: dict[str, Any] = {}
        if progress.exists():
            try:
                details = json.loads(progress.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                details = {}
        progress.unlink(missing_ok=True)
        progress_tmp.unlink(missing_ok=True)

        if "versions" not in details:
            details["versions"] = collect_versions()

        gpu = details.pop("gpu", None)
        peak = details.pop("peak", None)
        gpu_name = gpu or "UNKNOWN"
        platform_label = args.platform or detect_platform(gpu_name, is_cuda=bool(gpu))
        data["hardware"].update(
            gpu_name=gpu_name,
            peak_vram_mb=peak,
            platform=platform_label,
        )

        data["duration_sec"] = round(time.monotonic() - start, 3)
        if data["status"] == "ok" and (
            peak is None or peak >= LIMIT_MB or data["duration_sec"] > MAX_PRE_DAY7_DURATION_SEC
        ):
            data["status"] = "failed"
            data["error"] = "Missing peak VRAM or exceeded resource budget"

        details.update(
            target=TARGET,
            rank=LORA_RANK,
            alpha=LORA_ALPHA,
            dropout=LORA_DROPOUT,
            lr=LEARNING_RATE,
            optimizer="AdamW",
            precision="fp32",
            input_shape=[1, 3, 1024, 1024],
            below_limit=(peak < LIMIT_MB if peak is not None else None),
        )
        data["notes"] = json.dumps(details, sort_keys=True, allow_nan=False)

        with log_path.open("x", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, allow_nan=False)
            fh.write("\n")

        print(f"Run log written: {log_path}")
        print(json.dumps(data, indent=2))

    return 0 if data["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
