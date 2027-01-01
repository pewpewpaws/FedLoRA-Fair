#!/usr/bin/env python3
"""Multi-step, multi-block, 2-client SAM ViT-B + LoRA memory check (Issue #18).

Preserves ``scripts/smoke_test_lora.py`` (Day 3 FP32 single-step baseline) untouched
and adds targeted verification for the risks raised in Issue #18 plus the Mentor's
2026-12-30 feedback to evaluate 8-bit quantization against FP32 under matched settings:

1. Multi-block LoRA activation memory (``--blocks 11``, ``8-11``, ``0-11``, etc.).
2. Multi-step optimizer checks (``--steps >= 2`` so ``lora_A`` receives nonzero
   gradients after step 1's ``B = 0`` initialization).
3. Sequential simulated client handoff (``--clients 2``) with explicit optimizer
   cleanup and allocated/reserved VRAM drift measurement.
4. Matched precision/quantization comparison (``fp32``, ``amp_fp16``, ``amp_bf16``,
   and ``int8`` via ``bitsandbytes.nn.Linear8bitLt``).

Always writes one immutable JSON run log compatible with ``scripts/validate_logs.py``.
Uses synthetic inputs only (``is_test_eval: false``) and enforces ``8,192 MB`` VRAM
and ``900 s`` pre-Day-7 duration caps.
"""

from __future__ import annotations

import argparse
import datetime as dt
import functools
import gc
import hashlib
import importlib.metadata as md
import json
import os
import platform
import random
import re
import shlex
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Optional

LIMIT_MB = 8192
MAX_PRE_DAY7_DURATION_SEC = 900
DEFAULT_TIMEOUT_SEC = 870
MAX_VIT_B_BLOCK = 11

VERSION_PACKAGES = (
    "torch",
    "torchvision",
    "segment-anything",
    "peft",
    "bitsandbytes",
    "transformers",
    "accelerate",
    "safetensors",
    "numpy",
)


def parse_blocks(spec: str) -> list[int]:
    """Parse block specs like '11', '8-11', or '6,8-11' into sorted unique ints."""
    blocks: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            m = re.fullmatch(r"(\d+)-(\d+)", token)
            if not m:
                raise ValueError(f"Invalid block range '{token}' in '{spec}'")
            lo, hi = int(m.group(1)), int(m.group(2))
            if lo > hi:
                raise ValueError(f"Descending block range '{token}' in '{spec}'")
            blocks.update(range(lo, hi + 1))
        elif token.isdigit():
            blocks.add(int(token))
        else:
            raise ValueError(f"Invalid block token '{token}' in '{spec}'")
    if not blocks:
        raise ValueError("At least one ViT-B encoder block must be specified.")
    invalid = [b for b in blocks if not (0 <= b <= MAX_VIT_B_BLOCK)]
    if invalid:
        raise ValueError(
            f"Block index out of range for SAM ViT-B (0..{MAX_VIT_B_BLOCK}): {invalid}"
        )
    return sorted(blocks)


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
        return completed.stdout.strip() if completed.returncode == 0 else None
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
    return versions


def detect_platform(gpu_name: str, is_cuda: bool) -> str:
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"):
        low = gpu_name.lower()
        for key in ("t4", "l4", "a100", "v100"):
            if key in low:
                return f"colab_{key}"
        return "colab_cuda" if is_cuda else "colab_cpu"
    return "local"


def unique_log_path(output_dir: Path, run_id: str) -> tuple[str, Path]:
    log_path = output_dir / f"{run_id}.json"
    if not log_path.exists():
        return run_id, log_path
    idx = 1
    while True:
        cand = f"{run_id}-{idx:02d}"
        cand_path = output_dir / f"{cand}.json"
        if not cand_path.exists():
            return cand, cand_path
        idx += 1


@functools.lru_cache(maxsize=None)
def _make_flattened_linear8bit_class(base_cls: type[Any]) -> type[Any]:
    """Subclass a Linear8bitLt-compatible layer to accept >3D inputs like SAM (B, H, W, C).

    bitsandbytes 0.51.0's CUDA int8_linear_matmul only supports 2D/3D tensors.
    Subclasses ``base_cls`` directly so PEFT dispatch, module type checks,
    parameter names, and ``state``/``index`` attributes remain unchanged.
    """

    class _FlattenedLinear8bitLt(base_cls):  # type: ignore[valid-type, misc]
        def forward(self, x: Any, *args: Any, **kwargs: Any) -> Any:
            if x.ndim > 3:
                leading_shape = x.shape[:-1]
                out = super().forward(x.reshape(-1, x.shape[-1]), *args, **kwargs)
                return out.reshape(*leading_shape, out.shape[-1])
            return super().forward(x, *args, **kwargs)

    _FlattenedLinear8bitLt.__name__ = f"Flattened{base_cls.__name__}"
    _FlattenedLinear8bitLt.__qualname__ = _FlattenedLinear8bitLt.__name__
    return _FlattenedLinear8bitLt


def _quantize_linear_layers_int8(module: Any) -> int:
    """Replace frozen ``nn.Linear`` layers inside ``module`` with a shape-safe ``bnb.nn.Linear8bitLt``.

    Returns the number of layers replaced. Raises ``ImportError`` / ``RuntimeError``
    clearly if ``bitsandbytes`` is missing or incompatible with the current runtime.
    """
    import bitsandbytes as bnb  # type: ignore[import-not-found]
    import torch.nn as nn

    linear8bit_cls = _make_flattened_linear8bit_class(bnb.nn.Linear8bitLt)
    replaced = 0

    def _convert(parent: nn.Module) -> None:
        nonlocal replaced
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear):
                q_layer = linear8bit_cls(
                    child.in_features,
                    child.out_features,
                    bias=child.bias is not None,
                    has_fp16_weights=False,
                )
                q_layer.weight = bnb.nn.Int8Params(
                    child.weight.data.clone(),
                    requires_grad=False,
                    has_fp16_weights=False,
                )
                if child.bias is not None:
                    q_layer.bias = nn.Parameter(
                        child.bias.data.clone(), requires_grad=False
                    )
                setattr(parent, name, q_layer)
                replaced += 1
            else:
                _convert(child)

    _convert(module)
    if replaced == 0:
        raise RuntimeError("No nn.Linear layers were quantized in image_encoder.")
    return replaced


def decode_batch(model, features, sparse, dense):
    """SAM expects one image and one or more prompts for that image per call."""
    import torch
    if not (len(features) == len(sparse) == len(dense) > 0):
        raise ValueError("One prompt set per image is required")
    image_pe = model.prompt_encoder.get_dense_pe()
    masks = []
    for i in range(len(features)):
        logits, _ = model.mask_decoder(
            image_embeddings=features[i:i+1], image_pe=image_pe,
            sparse_prompt_embeddings=sparse[i:i+1],
            dense_prompt_embeddings=dense[i:i+1], multimask_output=False,
        )
        masks.append(logits)
    return torch.cat(masks, dim=0)


def worker(cfg: dict[str, Any], progress: Path) -> None:
    info: dict[str, Any] = {}
    tmp = progress.with_suffix(".tmp")

    def update(**items: Any) -> None:
        info.update(items)
        tmp.write_text(json.dumps(info, allow_nan=False), encoding="utf-8")
        tmp.replace(progress)

    update(versions=collect_versions())

    import torch
    from peft import LoraConfig, inject_adapter_in_model
    from segment_anything import sam_model_registry

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Run this memcheck on a GPU (e.g., Colab T4).")

    seed = int(cfg["seed"])
    blocks = cfg["blocks"]
    steps = int(cfg["steps"])
    clients = int(cfg["clients"])
    mode = str(cfg["mode"])
    bs = int(cfg["batch_size"])
    res = int(cfg["resolution"])
    rank = int(cfg["rank"])
    alpha = int(cfg["alpha"])
    lr = float(cfg["lr"])
    checkpoint = Path(cfg["checkpoint"])

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()

    gpu_name = torch.cuda.get_device_name(0)
    total_bytes = torch.cuda.get_device_properties(0).total_memory
    update(gpu=gpu_name, cuda=torch.version.cuda, total_vram_mb=round(total_bytes / (2**20), 2))

    mem_fraction = min(1.0, ((LIMIT_MB - 1) * (2**20)) / total_bytes)
    torch.cuda.set_per_process_memory_fraction(mem_fraction)

    try:
        with checkpoint.open("rb") as fh:
            digest = hashlib.file_digest(fh, "sha256").hexdigest()
        update(checkpoint=checkpoint.name, checkpoint_sha256=digest)

        model = sam_model_registry["vit_b"]()
        state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        model.requires_grad_(False)

        quantized_layers = 0
        if mode == "int8":
            quantized_layers = _quantize_linear_layers_int8(model.image_encoder)
            update(quantized_layers=quantized_layers)

        # Quantized layer construction may consume random draws.
        torch.manual_seed(seed)
        target_modules = [f"blocks.{b}.attn.qkv" for b in blocks]
        lora_cfg = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=0.0,
            bias="none",
            target_modules=target_modules,
        )
        inject_adapter_in_model(lora_cfg, model.image_encoder)
        model.cuda().train()

        train_params = {k: v for k, v in model.named_parameters() if v.requires_grad}
        if not train_params:
            raise RuntimeError(f"No trainable LoRA parameters injected for {target_modules}")

        update(
            target_modules=target_modules,
            trainable=sum(v.numel() for v in train_params.values()),
            total=sum(v.numel() for v in model.parameters()),
        )

        # Save initial detached adapter snapshot on CPU to simulate fresh client load.
        init_snapshot = {k: v.detach().cpu().clone() for k, v in train_params.items()}
        adapter_hash = hashlib.sha256()
        for key, tensor in sorted(init_snapshot.items()):
            adapter_hash.update(key.encode())
            adapter_hash.update(tensor.float().contiguous().numpy().tobytes())
        update(initial_adapter_sha256=adapter_hash.hexdigest())
        frozen_versions = [
            (p, p._version) for p in model.parameters() if not p.requires_grad
        ]

        amp_dtype = None
        use_scaler = False
        if mode == "amp_fp16":
            amp_dtype = torch.float16
            use_scaler = True
        elif mode == "amp_bf16":
            amp_dtype = torch.bfloat16

        client_reports: list[dict[str, Any]] = []
        lora_a_nonzero_seen = False

        for c_idx in range(clients):
            # Reset adapter weights from CPU snapshot (mimics receiving global round snapshot).
            with torch.no_grad():
                for k, v in train_params.items():
                    v.copy_(init_snapshot[k].to(v.device, dtype=v.dtype))

            torch.cuda.synchronize()
            before_alloc_mb = round(torch.cuda.memory_allocated() / (2**20), 2)
            before_res_mb = round(torch.cuda.memory_reserved() / (2**20), 2)

            opt = torch.optim.AdamW(train_params.values(), lr=lr, weight_decay=0.0)
            scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

            images = torch.Generator(device="cuda").manual_seed(seed + c_idx)
            step_logs: list[dict[str, Any]] = []
            for s_idx in range(1, steps + 1):
                opt.zero_grad(set_to_none=True)
                image = torch.rand(bs, 3, res, res, device="cuda", generator=images) * 255
                sq = slice(res // 3, (2 * res) // 3)
                image[:, :, sq, sq] = 220
                pt = float(res // 2)
                points = (
                    torch.tensor([[[pt, pt]]] * bs, device="cuda"),
                    torch.ones((bs, 1), dtype=torch.long, device="cuda"),
                )

                t0 = time.monotonic()
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                    features = model.image_encoder(model.preprocess(image))
                    sparse, dense = model.prompt_encoder(points=points, boxes=None, masks=None)
                    logits = decode_batch(model, features, sparse, dense)
                    if tuple(logits.shape) != (bs, 1, 256, 256):
                        raise RuntimeError(f"Unexpected mask shape {tuple(logits.shape)}")
                    target = torch.zeros_like(logits)
                    ts = slice(logits.shape[-1] // 3, (2 * logits.shape[-1]) // 3)
                    target[:, :, ts, ts] = 1
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)

                if not torch.isfinite(loss).item():
                    raise RuntimeError(f"Non-finite loss at client={c_idx}, step={s_idx}")

                scaler.scale(loss).backward()
                if use_scaler:
                    scaler.unscale_(opt)

                lora_a_sq = 0.0
                lora_b_sq = 0.0
                for k, p in train_params.items():
                    if p.grad is None or not torch.isfinite(p.grad).all().item():
                        raise RuntimeError(f"Missing/non-finite grad on {k} (client={c_idx}, step={s_idx})")
                    gn2 = p.grad.float().square().sum().item()
                    if ".lora_A." in k:
                        lora_a_sq += gn2
                    elif ".lora_B." in k:
                        lora_b_sq += gn2

                lora_a_norm = lora_a_sq**0.5
                lora_b_norm = lora_b_sq**0.5
                if lora_a_norm > 0:
                    lora_a_nonzero_seen = True

                before_step = {k: p.detach().clone() for k, p in train_params.items()} if s_idx <= 2 else {}
                scaler.step(opt)
                scaler.update()
                torch.cuda.synchronize()
                step_sec = round(time.monotonic() - t0, 4)

                changed = [k for k, v in before_step.items() if not torch.equal(v, train_params[k])]
                del before_step
                step_logs.append(
                    {
                        "step": s_idx,
                        "changed": changed if s_idx <= 2 else None,
                        "loss": round(loss.item(), 8),
                        "lora_a_grad_norm": round(lora_a_norm, 10),
                        "lora_b_grad_norm": round(lora_b_norm, 10),
                        "step_sec": step_sec,
                        "alloc_mb": round(torch.cuda.memory_allocated() / (2**20), 2),
                        "peak_mb": round(torch.cuda.max_memory_allocated() / (2**20), 2),
                    }
                )
                del image, points, features, sparse, dense, logits, target, loss

            # Explicit client-state cleanup before switching to next simulated hospital.
            opt.zero_grad(set_to_none=True)
            del opt, scaler, images
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

            after_alloc_mb = round(torch.cuda.memory_allocated() / (2**20), 2)
            after_res_mb = round(torch.cuda.memory_reserved() / (2**20), 2)
            client_reports.append(
                {
                    "client": c_idx,
                    "before_alloc_mb": before_alloc_mb,
                    "after_alloc_mb": after_alloc_mb,
                    "alloc_drift_mb": round(after_alloc_mb - before_alloc_mb, 2),
                    "before_reserved_mb": before_res_mb,
                    "after_reserved_mb": after_res_mb,
                    "reserved_drift_mb": round(after_res_mb - before_res_mb, 2),
                    "steps": step_logs,
                }
            )

            update(clients=client_reports)
        frozen_unchanged = all(p.grad is None and p._version == old for p, old in frozen_versions)
        update(
            clients=client_reports,
            lora_a_nonzero_seen=lora_a_nonzero_seen,
            frozen_unchanged=frozen_unchanged,
        )
        if not frozen_unchanged:
            raise RuntimeError("Frozen base parameter changed or received gradients.")
        if steps >= 2 and not lora_a_nonzero_seen:
            raise RuntimeError("lora_A gradient stayed zero across >= 2 steps.")
    finally:
        update(
            peak=round(torch.cuda.max_memory_allocated() / (2**20), 2),
            reserved=round(torch.cuda.max_memory_reserved() / (2**20), 2),
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--blocks", type=str, default="11", help="ViT-B blocks: e.g. '11', '8-11', '0-11'.")
    parser.add_argument("--steps", type=int, default=3, help="Steps per client (default 3; >= 2 verifies lora_A).")
    parser.add_argument("--clients", type=int, default=2, help="Sequential simulated clients (default 2).")
    parser.add_argument(
        "--mode",
        choices=("fp32", "amp_fp16", "amp_bf16", "int8"),
        default="fp32",
        help="Precision / quantization mode to compare against Day 3 FP32 baseline.",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--alpha", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--day", type=int, default=7)
    parser.add_argument("--owner", type=str, default="I3")
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/smoke_tests"))
    parser.add_argument("--platform", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    blocks = parse_blocks(args.blocks)
    if args.steps < 1 or args.clients < 1 or args.batch_size < 1:
        raise SystemExit("ERROR: --steps, --clients, and --batch-size must be >= 1.")

    cfg = {
        "checkpoint": str(args.checkpoint),
        "blocks": blocks,
        "steps": args.steps,
        "clients": args.clients,
        "mode": args.mode,
        "batch_size": args.batch_size,
        "resolution": args.resolution,
        "rank": args.rank,
        "alpha": args.alpha,
        "lr": args.lr,
        "seed": args.seed,
    }

    if args.worker:
        worker(cfg, args.worker)
        return 0

    start = time.monotonic()
    repo_root = Path(__file__).resolve().parent.parent
    git_commit, git_dirty = get_git_info(repo_root)
    base_rid = dt.datetime.now(dt.timezone.utc).strftime(
        f"d{args.day:02d}-smoke-none-s{args.seed}-%Y%m%d-%H%M%S"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rid, log_path = unique_log_path(args.output_dir, base_rid)
    progress = args.output_dir / f".{rid}.progress"
    progress_tmp = progress.with_suffix(".tmp")

    raw_argv = getattr(sys, "orig_argv", None) or [sys.executable, *sys.argv]
    data: dict[str, Any] = {
        "run_id": rid,
        "day": args.day,
        "owner": args.owner,
        "status": "failed",
        "error": None,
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
            "batch_size": args.batch_size,
            "max_steps": args.steps * args.clients,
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
        "command": shlex.join(raw_argv),
        "notes": "",
    }

    try:
        if data["git_dirty"]:
            raise RuntimeError("Use a clean Git checkout before running GPU memcheck.")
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
        data["hardware"].update(
            gpu_name=gpu_name,
            peak_vram_mb=peak,
            platform=args.platform or detect_platform(gpu_name, is_cuda=bool(gpu)),
        )
        data["duration_sec"] = round(time.monotonic() - start, 3)

        if data["status"] == "ok" and (
            peak is None
            or peak >= LIMIT_MB
            or (args.day < 7 and data["duration_sec"] > MAX_PRE_DAY7_DURATION_SEC)
        ):
            data["status"] = "failed"
            data["error"] = "Missing peak VRAM or exceeded resource budget"

        details.update(
            mode=args.mode,
            blocks=blocks,
            steps_per_client=args.steps,
            num_clients=args.clients,
            rank=args.rank,
            alpha=args.alpha,
            lr=args.lr,
            input_shape=[args.batch_size, 3, args.resolution, args.resolution],
            below_limit=(peak < LIMIT_MB if peak is not None else None),
        )
        data["notes"] = json.dumps(details, sort_keys=True, allow_nan=False)

        with log_path.open("x", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, allow_nan=False)
            fh.write("\n")

        print(f"Run log written: {log_path}")

    return 0 if data["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
