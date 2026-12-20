"""Play scripted bots against each other: game length, win rates and engine speed.

    .venv/bin/python scripts/bot_ladder.py --games 4000
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from freehold import engine as E  # noqa: E402


def run(lineups: list[list[str]], games: int, threads: int, round_cap: int, seed: int = 0):
    """lineups: list of seat lists; each game uses one lineup with seats rotated."""
    v = E.VecEnv(games, threads)
    rng = np.random.default_rng(seed)
    idx = np.arange(games, dtype=np.int32)
    nps, ctrls, names = [], [], []
    for i in range(games):
        lu = lineups[i % len(lineups)]
        k = (i // len(lineups)) % len(lu)
        seats = lu[k:] + lu[:k]
        names.append(seats)
        nps.append(len(seats))
        c = [E.bot_ctrl(s) for s in seats] + [0] * (E.MAXP - len(seats))
        ctrls.append(c)
    t = time.time()
    v.reset(idx, nps, np.array(ctrls), rng.integers(1, 2**63, games, dtype=np.uint64), round_cap, True)
    dt = time.time() - t
    info = v.info()
    assert (info[:, 0] == E.DK_OVER).all(), "bots-only games should finish inside reset"
    wins, played = Counter(), Counter()
    by_np = defaultdict(list)
    for i in range(games):
        for s, name in enumerate(names[i]):
            played[(len(names[i]), name)] += 1
            if info[i, 4] == s:
                wins[(len(names[i]), name)] += 1
        by_np[nps[i]].append(i)
    print(f"{games} games in {dt:.2f}s ({games / dt:.0f} games/s, {info[:, 7].sum() / dt / 1e6:.2f}M turns/s); "
          f"engine errors {info[:, 12].sum()}")
    for n, ids in sorted(by_np.items()):
        ids = np.array(ids)
        print(f"  {n}p: rounds mean {info[ids, 6].mean():.1f} median {np.median(info[ids, 6]):.0f} "
              f"p90 {np.percentile(info[ids, 6], 90):.0f}; ended by cap {info[ids, 8].mean() * 100:.1f}%; "
              f"trades/game {info[ids, 11].mean():.2f}; auctions/game {info[ids, 13].mean():.1f}")
    for key in sorted(played):
        print(f"  {key[0]}p {key[1]:7s} win {wins[key] / played[key] * 100:5.1f}% of {played[key]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=4000)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--cap", type=int, default=200)
    args = ap.parse_args()
    print("== all shark, 2/3/4 players")
    run([["shark"] * 2, ["shark"] * 3, ["shark"] * 4], args.games, args.threads, args.cap)
    print("== mixed tables")
    run([["shark", "eager", "saver", "random"], ["shark", "eager"], ["shark", "saver"], ["eager", "saver", "shark"]],
        args.games, args.threads, args.cap, seed=1)


if __name__ == "__main__":
    main()
