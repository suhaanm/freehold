"""Stage 2 training: search-guided self-play, starting from the stage 1 network.

    .venv/bin/python scripts/azero.py --init weights/ppo.safetensors --run runs/azero --hours 1.75
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/azero")
    ap.add_argument("--init", default="")
    ap.add_argument("--hours", type=float, default=1.75)
    ap.add_argument("--cfg", default="{}", help="JSON overrides for AZConfig")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.run, exist_ok=True)
    lib = os.path.join(args.run, "libfreehold.so")
    if not args.resume or not os.path.exists(lib):
        shutil.copy(os.path.join(ROOT, "engine", "libfreehold.so"), lib)
    os.environ["FREEHOLD_LIB"] = os.path.abspath(lib)
    from freehold.azero import AZConfig, ExpertIteration  # noqa: E402

    cfg = AZConfig(run=args.run, init=args.init, hours=args.hours, resume=args.resume, **json.loads(args.cfg))
    ExpertIteration(cfg).run()


if __name__ == "__main__":
    main()
