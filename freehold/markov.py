"""Exact landing probabilities for one token, as a Markov chain over rolls.

A state is either "free on space p, having rolled d doubles so far this turn" or "in the Lockup on
attempt k". Each roll of two dice moves to a new state; card spaces branch on the 16 cards of their deck
(drawn uniformly, which is what a shuffled deck averages to). The stationary distribution, divided by the
rate at which turns start, gives how often a token ends a turn's move on each space: the number that
prices every district.
"""
from __future__ import annotations

import numpy as np

from . import board as B

N = B.N_SPACES
N_FREE = N * 3
J0 = N_FREE  # jail attempt states J0, J1, J2
N_STATES = N_FREE + 3

DICE = [(a, b) for a in range(1, 7) for b in range(1, 7)]


def _nearest(pos: int, members: list[int]) -> int:
    for k in range(1, N + 1):
        if (pos + k) % N in members:
            return (pos + k) % N
    raise AssertionError


def resolve(pos: int, depth: int = 0) -> list[tuple[float, int]]:
    """Where a token that lands on `pos` ends up, as (probability, final space). -1 means the Lockup."""
    kind = B.SPACES[pos].kind
    if kind == B.K_GOTOJAIL:
        return [(1.0, -1)]
    if kind not in (B.K_FORTUNE, B.K_CIVIC) or depth > 2:
        return [(1.0, pos)]
    deck = B.FORTUNE if kind == B.K_FORTUNE else B.CIVIC
    out: list[tuple[float, int]] = []
    for c in deck:
        p = 1.0 / len(deck)
        if c.kind == B.C_MOVE_TO:
            out.append((p, c.a))
        elif c.kind == B.C_MOVE_BY:
            out += [(p * q, f) for q, f in resolve((pos + c.a) % N, depth + 1)]
        elif c.kind == B.C_NEAREST_LINE:
            out.append((p, _nearest(pos, B.LINES)))
        elif c.kind == B.C_NEAREST_UTIL:
            out.append((p, _nearest(pos, B.UTILS)))
        elif c.kind == B.C_JAIL:
            out.append((p, -1))
        else:
            out.append((p, pos))
    return out


def transition(stay_in_jail: bool) -> tuple[np.ndarray, np.ndarray]:
    """T[s, s'] over roll states, and L[s, x]: the probability that a roll from s ends its move on x."""
    T = np.zeros((N_STATES, N_STATES))
    L = np.zeros((N_STATES, N))

    def land(s: int, p: float, q: int, doubles: bool, d_next: int):
        for pr, f in resolve(q):
            if f < 0:
                T[s, J0] += p * pr
                L[s, B.JAIL_POS] += p * pr  # arrested tokens end the move in the Lockup
            else:
                L[s, f] += p * pr
                T[s, f * 3 + (d_next if doubles else 0)] += p * pr

    for pos in range(N):
        for d in range(3):
            s = pos * 3 + d
            for a, b in DICE:
                p = 1 / 36
                if a == b and d == 2:
                    T[s, J0] += p
                    L[s, B.JAIL_POS] += p
                    continue
                land(s, p, (pos + a + b) % N, a == b, d + 1)
    for k in range(3):
        s = J0 + k
        for a, b in DICE:
            p = 1 / 36
            if not stay_in_jail:  # pay the fine and roll as a free token
                if a == b:
                    land(s, p, (B.JAIL_POS + a + b) % N, True, 1)
                else:
                    land(s, p, (B.JAIL_POS + a + b) % N, False, 0)
            elif a == b or k == 2:  # doubles leave without a second roll; the third miss pays and moves
                land(s, p, (B.JAIL_POS + a + b) % N, False, 0)
            else:
                T[s, J0 + k + 1] += p
    assert np.allclose(T.sum(1), 1)
    return T, L


def stationary(T: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eig(T.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))])
    pi = pi / pi.sum()
    assert np.allclose(pi @ T, pi, atol=1e-10)
    return pi


def landing_per_turn(stay_in_jail: bool = False) -> np.ndarray:
    """Expected number of times a token ends a move on each space, per turn it takes."""
    T, L = transition(stay_in_jail)
    pi = stationary(T)
    turn_starts = pi[0:N_FREE:3].sum() + pi[J0:].sum()
    return (pi @ L) / turn_starts


def rolls_per_turn(stay_in_jail: bool = False) -> float:
    T, _ = transition(stay_in_jail)
    pi = stationary(T)
    return 1.0 / (pi[0:N_FREE:3].sum() + pi[J0:].sum())


def district_table(rate: np.ndarray) -> list[dict]:
    """Investment, expected rent per opponent turn and payback (opponent turns) by building level."""
    rows = []
    for g, grp in enumerate(B.GROUPS):
        members = B.GROUP_MEMBERS[g]
        price = sum(B.SPACES[p].price for p in members)
        row = {"group": grp.name, "size": len(members), "price": price, "land": float(rate[members].sum())}
        for lvl in range(6):
            invest = price + lvl * grp.house_cost * len(members)
            income = sum(rate[p] * B.SPACES[p].rents[lvl] * (2 if lvl == 0 else 1) for p in members)
            row[f"inv{lvl}"] = invest
            row[f"inc{lvl}"] = income
            row[f"payback{lvl}"] = invest / income
        rows.append(row)
    return rows
