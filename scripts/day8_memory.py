"""Offline plan by default. Run one named synthetic suite only during its booking."""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SHA = "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def plan(suite):
    batches = [1] if suite == "short" else [1, 2]
    return [(batch, mode, 3 if suite == "short" else 25)
            for batch in batches for mode in ("fp32", "int8")]


def check(data, batch, mode, steps, sha, day):
    n = json.loads(data["notes"])
    hw = data["hardware"]
    if data["status"] != "ok":
        raise ValueError(data["error"])
    if not (data["day"] == day and data["git_commit"] == sha and not data["git_dirty"]
            and data["method"] == "smoke" and not data["is_test_eval"] and data["seed"] == 0
            and data["budget"] == dict(batch_size=batch, max_steps=2*steps, rounds=0, local_epochs=0)
            and "T4" in hw["gpu_name"] and 0 < hw["peak_vram_mb"] < 8192
            and n["mode"] == mode and n["checkpoint_sha256"] == SHA and n["blocks"] == [11]
            and n["frozen_unchanged"] and n["trainable"] == 12288 and len(n["clients"]) == 2
            and n.get("quantized_layers", 0) == (48 if mode == "int8" else 0)):
        raise ValueError("Configuration or hardware checks failed")
    times = []
    for c in n["clients"]:
        rows = c["steps"]
        if len(rows) != steps or not all(math.isfinite(x["loss"]) for x in rows):
            raise ValueError("Invalid loss or step count")
        for i, side in enumerate("BA"):
            if rows[i]["lora_"+side.lower()+"_grad_norm"] <= 0 or not any(
                    ".lora_"+side+"." in name for name in rows[i]["changed"]):
                raise ValueError("Missing adapter update: " + side)
        times.extend(x["step_sec"] for x in rows[2:])
    first, second = n["clients"]
    drift = round(second["after_alloc_mb"]-first["after_alloc_mb"], 2)
    return (n["initial_adapter_sha256"], drift, statistics.median(times))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--suite", choices=["short","e0"], default="e0")
    cli.add_argument("--run", action="store_true")
    cli.add_argument("--day", type=int)
    cli.add_argument("--booking", help="Team booking reference, never a token")
    cli.add_argument("--start", help="Booked IST start YYYY-MM-DD HH:MM")
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    cases = plan(args.suite)
    print("Batch, mode, steps per client (two clients)", cases)
    if not args.run:
        print("Offline plan only. No GPU, no experiment log.")
        return
    if not all([args.booking, args.start, args.day, args.checkpoint, args.output]):
        cli.error("Supply booking, start, actual day, checkpoint and a new output directory")
    slot = dt.datetime.strptime(args.start, "%Y-%m-%d %H:%M").replace(tzinfo=IST)
    elapsed = (dt.datetime.now(IST)-slot).total_seconds()
    if not 0 <= elapsed < 900 or not 1 <= args.day <= 12 or (
            args.day == 12 and slot.hour*60 + slot.minute > 885):
        cli.error("Outside the booked window or project cutoff")
    deadline = time.monotonic()+900-elapsed
    dest = args.output.resolve()
    if dest.is_relative_to(ROOT) or dest.exists():
        cli.error("Use a new directory outside the checkout")
    def git(*argv):
        return subprocess.check_output(["git", *argv], cwd=ROOT, text=True).strip()
    sha = git("rev-parse", "HEAD")
    if git("status","--porcelain"):
        cli.error("Dirty checkout")
    with args.checkpoint.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            cli.error("Checkpoint digest mismatch")
    logs = dest/"smoke_tests"
    logs.mkdir(parents=True)
    (dest/"booking.txt").write_text(f"{args.booking}\n{args.start} IST\n{sha}\n", encoding="utf-8")
    table = dest/"memory.md"
    table.write_text("| Raw log | Batch | Mode | Peak MiB | Reserved MiB | Cleanup delta MiB | Median step s | Review |\n"
                     "|---|---:|---|---:|---:|---:|---:|---|\n", encoding="utf-8")
    initial = None
    for i,(batch,mode,steps) in enumerate(cases):
        seconds = min(840, int((deadline-time.monotonic()-40)/(len(cases)-i))-8)
        if seconds < 30:
            raise SystemExit("Stop. Insufficient slot time. Preserve all existing logs.")
        prior = set(logs.glob("*.json"))
        cmd = [sys.executable, "scripts/smoke_test_lora_memcheck.py",
               "--day",str(args.day),"--checkpoint",str(args.checkpoint.resolve()),
               "--output-dir",str(logs),"--blocks","11","--batch-size",str(batch),
               "--steps",str(steps),"--clients","2","--mode",mode,"--seed","0"]
        result = subprocess.run(cmd,cwd=ROOT,env={**os.environ,"SMOKE_TIMEOUT":str(seconds)})
        new = set(logs.glob("*.json"))-prior
        if len(new) != 1:
            raise SystemExit("Expected one new raw log. Inspect diagnostics.")
        path = new.pop()
        d = json.loads(path.read_text(encoding="utf-8"))
        h = d["hardware"]
        reserved = json.loads(d["notes"]).get("reserved")
        drift = median = None
        review = "OK"
        try:
            key, drift, median = check(d,batch,mode,steps,sha,args.day)
            if initial is None:
                initial = key
            if key != initial or drift > 0 or result.returncode:
                raise ValueError("Inspect initialization, cleanup or exit code")
        except (ValueError,KeyError,TypeError,IndexError) as exc:
            review = "Review"
            print(exc)
        with table.open("a",encoding="utf-8") as f:
            f.write(f"| {path.name} | {batch} | {mode} | {h['peak_vram_mb']} | {reserved} | {drift} | {median} | {review} |\n")
        subprocess.run([sys.executable,"scripts/validate_logs.py","--runs-dir",str(logs)],cwd=ROOT,check=True)
        if review != "OK":
            raise SystemExit("Preserve raw evidence. Review before continuing.")
    print(table.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
