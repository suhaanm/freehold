"""Print the economy table: landing rates, rents and payback for every district.

    .venv/bin/python scripts/design_economy.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from freehold import board as B  # noqa: E402
from freehold import markov  # noqa: E402
from freehold.markov import district_table  # noqa: E402


def main():
    for stay in (False, True):
        rate = markov.landing_per_turn(stay)
        print(f"\n== jail strategy: {'stay' if stay else 'pay'}; rolls/turn {markov.rolls_per_turn(stay):.3f}")
        order = np.argsort(-rate)
        print("most landed:", ", ".join(f"{B.SPACES[i].name}({i}) {rate[i]*100:.2f}%" for i in order[:8]))
        print("least landed:", ", ".join(f"{B.SPACES[i].name}({i}) {rate[i]*100:.2f}%" for i in order[-5:]))
    rate = 0.5 * (markov.landing_per_turn(False) + markov.landing_per_turn(True))
    print("\nStreets: price, house cost, rents (base, 1-4 houses, hotel)")
    for p in B.STREETS:
        s = B.SPACES[p]
        print(f"  {p:2d} {s.name:18s} {B.GROUPS[s.group].name:17s} {s.price:4d} {s.house_cost:4d} {s.rents}")
    print("\nPayback in opponent turns (investment / expected rent per opponent turn)")
    print(f"{'district':17s} {'n':>2s} {'land%':>6s} {'set':>6s} {'1h':>6s} {'2h':>6s} {'3h':>6s} {'4h':>6s} "
          f"{'hotel':>6s} {'3h cost':>8s} {'3h inc':>7s}")
    for r in district_table(rate):
        print(f"{r['group']:17s} {r['size']:2d} {r['land']*100:6.2f} " +
              " ".join(f"{r[f'payback{k}']:6.1f}" for k in range(6)) + f" {r['inv3']:8d} {r['inc3']:7.1f}")
    for k in range(1, 5):
        inc = sum(rate[p] for p in B.LINES) * B.LINE_RENT[k] * k / 4
        print(f"lines x{k}: income/opp-turn {inc:6.2f}, payback {k * B.LINE_PRICE / inc:6.1f}")
    for k in (1, 2):
        inc = sum(rate[p] for p in B.UTILS) * 7 * B.UTIL_MULT[k] * k / 2
        print(f"utilities x{k}: income/opp-turn {inc:6.2f}, payback {k * B.UTIL_PRICE / inc:6.1f}")


if __name__ == "__main__":
    main()
