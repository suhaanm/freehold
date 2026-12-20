"""Fit the partner model: how the scripted bots answer offers (freehold/partner.py).

The network plays tables of bots, half of its offers picked at random among the deals that would gain
it something, and the model is fit to the answers.

    .venv/bin/python scripts/fit_partner.py --weights weights/azero.safetensors --games 3000
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

import mlx.core as mx  # noqa: E402

from freehold.partner import PartnerModel, collect  # noqa: E402

# Mostly the main benchmark (sharks at three and four players), some of the other bots.
TABLES = ([["shark", "shark"]] * 4 + [["shark"] * 3] * 3 +
          [["shark", "eager", "saver"], ["eager", "eager"], ["eager"] * 3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/azero.safetensors")
    ap.add_argument("--games", type=int, default=3000)
    ap.add_argument("--explore", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="weights/partners.safetensors")
    a = ap.parse_args()
    mx.random.seed(a.seed)
    x, y, _ = collect(a.weights, TABLES, a.games, explore=a.explore, threads=a.threads, seed=a.seed)
    m = PartnerModel()
    fit = m.fit(x, y, epochs=a.epochs, seed=a.seed)
    print(fit)
    m.save(a.out, dict(fit=fit, weights=a.weights, games=a.games, explore=a.explore, offers=int(len(y))))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
