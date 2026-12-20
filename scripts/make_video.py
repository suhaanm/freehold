"""Render a recorded game to MP4 (and a short GIF for the README).

    .venv/bin/python scripts/make_video.py --weights weights/freehold.safetensors --out media/selfplay.mp4

With --pick N, N games are played first and the most eventful one (deals made, lead changes, a sensible
length) is rendered.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from freehold import engine as E  # noqa: E402
from freehold import render as R  # noqa: E402
from freehold.record import record_game  # noqa: E402

HOLD = {"offer": 5, "accept": 4, "decline": 3, "auction": 3, "card": 4, "over": 18, "build": 1, "mortgage": 1,
        "unmortgage": 1, "sell": 1, "buy": 2, "decline_buy": 2, "roll": 2, "jail_roll": 2, "jail": 2}


def portable(spec: str) -> str:
    """A player spec without the machine-specific part of its weights path."""
    kind, _, rest = spec.partition(":")
    path, q, query = rest.partition("?")
    if os.path.isabs(path):
        root = os.path.abspath(ROOT)
        path = os.path.relpath(path, root) if path.startswith(root) else os.path.basename(path)
    return f"{kind}:{path}{q}{query}" if rest else spec


def interest(rec) -> float:
    """How watchable a game is: deals, changes of leader, and not too short or too long."""
    deals = sum(f.kind == "accept" for f in rec.frames)
    leaders, last = 0, -1
    for f in rec.frames:
        s = E.parse_snapshot(E.Game.from_bytes(f.state).snapshot())
        lead = int(np.argmax(np.where(s["alive"][:s["np"]] > 0, s["worth"][:s["np"]], -1)))
        leaders += lead != last
        last = lead
    n = len(rec.frames)
    length = 1.0 if 250 <= n <= 700 else 0.3
    return (2 * deals + min(leaders, 12)) * length


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--specs", default="", help="comma-separated player specs (default: the network in every seat)")
    ap.add_argument("--players", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pick", type=int, default=1)
    ap.add_argument("--out", default="media/selfplay.mp4")
    ap.add_argument("--gif", default="")
    ap.add_argument("--gif_seconds", type=float, default=36)
    ap.add_argument("--gif_start", type=float, default=0)
    ap.add_argument("--still", default="", help="also save one frame (at --still_at of the way through) as PNG")
    ap.add_argument("--still_at", type=float, default=0.6)
    ap.add_argument("--fps", type=int, default=6)
    ap.add_argument("--header", default="Four copies of the network")
    ap.add_argument("--subheader", default="moves from the policy, deals priced by the forecast")
    args = ap.parse_args()
    specs = args.specs.split(",") if args.specs else [f"net:{args.weights}"] * args.players
    seed = args.seed
    if args.pick > 1:
        best = None
        for k in range(args.pick):
            rec = record_game(specs, seed=args.seed + k)
            sc = interest(rec)
            print(f"seed {args.seed + k}: {len(rec.frames)} frames, interest {sc:.1f}", flush=True)
            if best is None or sc > best[0]:
                best = (sc, args.seed + k)
        seed = best[1]
    rec = record_game(specs, seed=seed, forecaster=args.weights)
    print(f"rendering seed {seed}: {len(rec.frames)} frames, winner {rec.names[rec.winner]}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                           f"{R.W}x{R.H}", "-r", str(args.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                           "-crf", "21", "-preset", "slow", args.out], stdin=subprocess.PIPE)
    hist, caps = [], []
    still_i = int(args.still_at * len(rec.frames))
    for i, f in enumerate(rec.frames):
        hist.append(f.win[:rec.np])
        caps.insert(0, f.caption)
        s = E.parse_snapshot(E.Game.from_bytes(f.state).snapshot())
        img = R.render(s, rec.names, caps, win=f.win, luck=f.luck, history=hist, dice=f.dice, card=f.card,
                       focus=f.focus, header=args.header, subheader=args.subheader,
                       round_label=f"round {s['round'] + 1}")
        buf = np.asarray(img, np.uint8).tobytes()
        for _ in range(HOLD.get(f.kind, 1)):
            ff.stdin.write(buf)
        if args.still and i == still_i:
            img.save(args.still)
    ff.stdin.close()
    ff.wait()
    print("wrote", args.out)
    trace = []
    for f in rec.frames:
        s = E.parse_snapshot(E.Game.from_bytes(f.state).snapshot())
        trace.append(dict(round=s["round"] + 1, kind=f.kind, actor=int(f.actor), caption=f.caption,
                          win=[round(float(x), 4) for x in f.win[:rec.np]],
                          luck=[round(float(x), 4) for x in f.luck[:rec.np]],
                          worth=[int(x) for x in s["worth"][:rec.np]], cash=[int(x) for x in s["cash"][:rec.np]]))
    with open(os.path.splitext(args.out)[0] + ".json", "w") as fh:
        json.dump(dict(names=rec.names, specs=[portable(x) for x in rec.specs], seed=seed, winner=rec.winner,
                       frames=trace), fh)
    if args.gif:
        vf = (f"fps=5,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];"
              f"[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(args.gif_start), "-t", str(args.gif_seconds),
                        "-i", args.out, "-vf", vf, args.gif], check=True)
        print("wrote", args.gif, f"{os.path.getsize(args.gif) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
