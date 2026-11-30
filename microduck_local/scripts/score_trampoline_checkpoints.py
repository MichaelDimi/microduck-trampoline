"""Score every checkpoint of a trampoline run on the SAME episodes, one table.

Exports each `checkpoints/model_<tag>.zip` (and the final model) to ONNX
once, then runs `scripts/eval_trampoline.py`'s scorer on identical seeds, so
a row-to-row difference is the policy and nothing else.

  uv run python scripts/score_trampoline_checkpoints.py runs/<run> \\
      --mat cloth --start drop --episodes 10 [--teacher runs/tramp-clone-s6/policy.onnx]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_trampoline as E  # noqa: E402
from microduck_local.select_run import checkpoints  # noqa: E402


def _export(run_dir: Path, tag: str, model_path: Path, vn_path: Path) -> Path:
    from microduck_local.export_onnx import export
    out = run_dir / "checkpoints" / "probes" / tag / "policy.onnx"
    if out.exists() and out.stat().st_mtime >= max(model_path.stat().st_mtime, vn_path.stat().st_mtime):
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    export(run_dir, out, model_path=model_path, vn_path=vn_path)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--mat", default="cloth", choices=("plate", "cloth"))
    ap.add_argument("--start", default="drop", choices=("drop", "stand"))
    ap.add_argument("--drop-lo", type=float, default=0.08)
    ap.add_argument("--drop-hi", type=float, default=0.18)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--flip-deg", type=float, default=340.0)
    ap.add_argument("--dr", action="store_true")
    ap.add_argument("--mat-dr", action="store_true")
    ap.add_argument("--teacher", default=None, help="an ONNX to score as the first row (the warm start)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cands: list[tuple[str, Path]] = []
    if args.teacher:
        cands.append(("warm-start", Path(args.teacher)))
    for tag, mp, vn in checkpoints(args.run_dir):
        cands.append((tag, _export(args.run_dir, tag, mp, vn)))
    if not cands:
        raise SystemExit(f"nothing to score under {args.run_dir}")

    env = E.make_env(args, args.seed)
    table = []
    for tag, onnx in cands:
        act, _ = E._policy(str(onnx))
        rows = [E.run_episode(env, act, args.seed + k, args.flip_deg) for k in range(args.episodes)]
        n = len(rows)
        row = dict(
            tag=tag, n=n,
            success=sum(r["success"] for r in rows),
            flip=sum(r["flip"] for r in rows),
            held=sum(r["held_2s"] for r in rows),
            head_eps=sum(r["head_s"] > 0 for r in rows), head_s=float(np.mean([r["head_s"] for r in rows])),
            body_eps=sum(r["body_s"] > 0 for r in rows), body_s=float(np.mean([r["body_s"] for r in rows])),
            shift=float(np.mean([r["foot_shift_m"] for r in rows])),
            settle=float(np.mean([r["settle_s"] for r in rows if r["settle_s"] is not None] or [float("nan")])),
            warnings=sum(r["warnings"] for r in rows), rows=rows,
        )
        table.append(row)
        print(f"  {tag:>12s}: strict {row['success']:2d}/{n}  flip {row['flip']:2d}/{n}  held2s {row['held']:2d}/{n}  "
              f"head {row['head_eps']:2d} eps {row['head_s']:.2f}s  body {row['body_eps']:2d} eps {row['body_s']:.2f}s  "
              f"shift {row['shift']:.3f}  settle {row['settle']:.2f}s" + (f"  WARN {row['warnings']}" if row["warnings"] else ""),
              flush=True)
    print(f"\n{args.run_dir.name} | mat={args.mat} start={args.start}"
          + (f" drop={args.drop_lo}-{args.drop_hi}" if args.start == "drop" else "")
          + f" | seeds {args.seed}..{args.seed + args.episodes - 1} | strict = flip>={args.flip_deg:.0f}°, "
          "no head/body contact, upright 2 s, feet < 0.5 m")
    if args.out:
        Path(args.out).write_text(json.dumps({"args": vars(args) | {"run_dir": str(args.run_dir)}, "table": table}, indent=1))
        print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
