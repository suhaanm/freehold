"""Stage 1 training: PPO self-play.

    .venv/bin/python scripts/train.py --run runs/ppo --hours 4.5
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
    ap.add_argument("--run", default="runs/ppo")
    ap.add_argument("--hours", type=float, default=4.5)
    ap.add_argument("--envs", type=int, default=768)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32768)
    ap.add_argument("--max_updates", type=int, default=1_000_000)
    ap.add_argument("--net", default="{}")
    ap.add_argument("--cfg", default="{}", help="JSON overrides for PPOConfig")
    ap.add_argument("--init", default="")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.run, exist_ok=True)
    # Train against a private copy of the engine, so rebuilding engine/ cannot disturb a running job.
    lib = os.path.join(args.run, "libfreehold.so")
    if not args.resume or not os.path.exists(lib):
        shutil.copy(os.path.join(ROOT, "engine", "libfreehold.so"), lib)
    os.environ["FREEHOLD_LIB"] = os.path.abspath(lib)
    from freehold.ppo import PPOConfig, Trainer  # noqa: E402

    cfg = PPOConfig(run=args.run, hours=args.hours, envs=args.envs, threads=args.threads, batch=args.batch,
                    max_updates=args.max_updates, net=json.loads(args.net), init=args.init, resume=args.resume,
                    **json.loads(args.cfg))
    Trainer(cfg).run()


if __name__ == "__main__":
    main()
