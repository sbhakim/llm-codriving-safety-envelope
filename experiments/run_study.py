"""Run a study from a JSON config in experiments/configs.

Every variant is a separate run_mc.py call writing to output/studies/<name>/<tag>/.
"set" at the top level applies to all variants; a variant's own "set" is applied after it.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_commands(cfg, workers, outroot):
    grid = cfg["grid"]
    for variant in cfg["variants"]:
        cmd = [sys.executable, str(ROOT / "experiments" / "run_mc.py"),
               "--scenarios", *grid["scenarios"], "--humans", *grid["humans"],
               "--llm-backends", *grid["llm_backends"], "--allocators", *grid["allocators"],
               "--seeds", cfg["seeds"], "--horizon", str(cfg.get("horizon", 30.0)),
               "--workers", str(workers), "--outdir", str(outroot / cfg["name"] / variant["tag"])]
        for key, value in {**cfg.get("set", {}), **variant.get("set", {})}.items():
            cmd += ["--set", f"{key}={value}"]
        yield variant["tag"], cmd


_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def validate_config(cfg, path):
    """Fail before anything is written: names must be plain path components, seeds a range."""
    names = [cfg.get("name", "")] + [v.get("tag", "") for v in cfg.get("variants", [])]
    for n in names:
        if not isinstance(n, str) or not _NAME.match(n) or ".." in n:
            raise SystemExit(f"{path}: study name / variant tag {n!r} must be a single safe path component")
    tags = names[1:]
    if not tags or len(set(tags)) != len(tags):
        raise SystemExit(f"{path}: variant tags must be present and unique")
    if not re.fullmatch(r"\d+(-\d+)?", str(cfg.get("seeds", ""))):
        raise SystemExit(f"{path}: seeds must look like 'A-B' or 'A'")
    lo, _, hi = cfg["seeds"].partition("-")
    if hi and int(hi) < int(lo):
        raise SystemExit(f"{path}: empty seed range")
    for k in ("scenarios", "humans", "llm_backends", "allocators"):
        if not cfg.get("grid", {}).get(k):
            raise SystemExit(f"{path}: grid.{k} missing or empty")


def job_count(cfg):
    g = cfg["grid"]
    lo, _, hi = cfg["seeds"].partition("-")
    n_seeds = int(hi or lo) - int(lo) + 1
    per = len(g["scenarios"]) * len(g["humans"]) * len(g["llm_backends"]) * len(g["allocators"]) * n_seeds
    return per, per * len(cfg["variants"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=60)
    ap.add_argument("--outroot", type=Path, default=ROOT / "output" / "studies")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing study directory")
    args = ap.parse_args()
    args.outroot = args.outroot.resolve()
    cfg = json.loads(args.config.read_text())
    validate_config(cfg, args.config)
    tags = [v["tag"] for v in cfg["variants"]]
    study_dir = args.outroot / cfg["name"]
    if not args.dry_run:
        if study_dir.exists() and any(study_dir.iterdir()):
            if not args.overwrite:
                raise SystemExit(f"{study_dir} exists; pass --overwrite to replace it")
            # keep the old study instead of deleting it
            import time
            backup = args.outroot / f"{cfg['name']}.replaced-{time.strftime('%Y%m%d-%H%M%S')}"
            study_dir.rename(backup)
            print(f"previous study moved to {backup}")
        study_dir.mkdir(parents=True)
        (study_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    per, total = job_count(cfg)
    print(f"study={cfg['name']} variants={len(cfg['variants'])} runs/variant={per} total={total}")
    for tag, cmd in build_commands(cfg, args.workers, args.outroot):
        if args.dry_run:
            print(tag, " ".join(cmd[2:]))
            continue
        print(f"[{tag}]", flush=True)
        subprocess.run(cmd, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
