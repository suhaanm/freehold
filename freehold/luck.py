"""Luck accounting: how much of each game's result came from the dice and cards.

At every chance event (a roll, a jail roll, a card) the engine expands all outcomes exactly, down to the next
decision. The network forecasts every seat's chance of winning at each leaf, so

    luck(event) = forecast after what actually happened - average forecast over everything that could have.

A luck term has expectation zero under the true dice and card odds whatever the forecaster, so subtracting a
player's summed luck from its result leaves an unbiased estimate of its expected result with much of the
dice noise taken out. With a good forecaster the variance drops a lot, so fewer games separate two players.
"""
from __future__ import annotations

import ctypes

import numpy as np

from . import engine as E
from .agent import NetController

lib = E.lib
_vp, _i32p, _u8p, _f32p = E._vp, E._i32p, E._u8p, E._f32p
E._sig("venv_chance_log", None, _vp, ctypes.c_int)
E._sig("venv_chance_log_count", ctypes.c_int, _vp, ctypes.c_int)
E._sig("venv_chance_log_take", None, _vp, ctypes.c_int, _u8p, _i32p)
E._sig("venv_luck_expand", None, _vp, ctypes.c_int, _u8p, ctypes.c_int, _i32p, _i32p)
E._sig("venv_luck_fill", None, _vp, _i32p, _f32p, _i32p, _f32p, _i32p, _i32p, _i32p)

LEAF_CAP = 768
CHUNK = 192


def enable_log(venv: E.VecEnv, on: bool = True):
    lib.venv_chance_log(venv.ptr, int(on))


def take_log(venv: E.VecEnv, env: int) -> tuple[np.ndarray, np.ndarray]:
    n = lib.venv_chance_log_count(venv.ptr, env)
    games = np.zeros((n, E.GAME_BYTES), np.uint8)
    codes = np.zeros(n, np.int32)
    if n:
        lib.venv_chance_log_take(venv.ptr, env, games.ctypes.data_as(_u8p), codes.ctypes.data_as(_i32p))
    return games, codes


def _expand(ctl: NetController, venv: E.VecEnv, games: np.ndarray, np_: int):
    """Expand chance states. Yields (i, probabilities, absolute values, first-level index, first-level codes)."""
    for s in range(0, len(games), CHUNK):
        g = np.ascontiguousarray(games[s:s + CHUNK])
        m = len(g)
        counts = np.zeros(m, np.int32)
        ntop = np.zeros(m, np.int32)
        lib.venv_luck_expand(venv.ptr, m, g.ctypes.data_as(_u8p), LEAF_CAP, counts.ctypes.data_as(_i32p),
                             ntop.ctypes.data_as(_i32p))
        offsets = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int32)
        total = int(counts.sum())
        obs = np.zeros((total, E.OBS_DIM), np.float32)
        dec = np.zeros(total, np.int32)
        prob = np.zeros(total, np.float32)
        top = np.zeros(total, np.int32)
        win = np.zeros(total, np.int32)
        tcodes = np.full(m * 32, -1, np.int32)
        lib.venv_luck_fill(venv.ptr, offsets.ctypes.data_as(_i32p), obs.ctypes.data_as(_f32p),
                           dec.ctypes.data_as(_i32p), prob.ctypes.data_as(_f32p), top.ctypes.data_as(_i32p),
                           win.ctypes.data_as(_i32p), tcodes.ctypes.data_as(_i32p))
        rel = ctl.win(obs) if total else np.zeros((0, E.MAXP), np.float32)
        v = np.zeros((total, E.MAXP), np.float32)  # relative seats (from each leaf's decider) to absolute
        for r in range(np_):
            v[np.arange(total), (dec + r) % np_] = rel[:, r]
        ended = win >= 0
        v[ended] = 0.0
        v[np.flatnonzero(ended), win[ended]] = 1.0
        tcodes = tcodes.reshape(m, 32)
        for i in range(m):
            if counts[i] == 0:
                continue
            sl = slice(offsets[i], offsets[i] + counts[i])
            yield s + i, prob[sl].astype(np.float64), v[sl], top[sl], tcodes[i, :ntop[i]]


def event_luck(ctl: NetController, venv: E.VecEnv, games: np.ndarray, codes: np.ndarray, np_: int):
    """Luck of each logged chance event, per absolute seat.

    Returns (luck (n, 4), value_before (n, 4), value_after (n, 4), kind (n,)): kind is the phase of the event
    (roll, jail roll, card). An event too large to expand gets zero luck.
    """
    n = len(games)
    luck = np.zeros((n, E.MAXP), np.float32)
    before = np.zeros((n, E.MAXP), np.float32)
    after = np.zeros((n, E.MAXP), np.float32)
    kind = np.array([E.parse_phase(g) for g in games], np.int32) if n else np.zeros(0, np.int32)
    for i, p, v, tp, tcodes in _expand(ctl, venv, games, np_):
        expect = (p[:, None] * v).sum(0) / p.sum()
        j = np.flatnonzero(tcodes == codes[i])
        if len(j) == 0:
            continue
        sel = tp == j[0]
        got = (p[sel, None] * v[sel]).sum(0) / p[sel].sum()
        before[i], after[i] = expect, got
        luck[i] = got - expect
    return luck, before, after, kind


def state_values(ctl: NetController, venv: E.VecEnv, games: np.ndarray, np_: int) -> np.ndarray:
    """Every seat's chance of winning in each state (absolute seats): the network's forecast at decisions,
    its exact expectation over the outcomes at chance events, the result in finished games."""
    n = len(games)
    out = np.zeros((n, E.MAXP), np.float32)
    chance, plain, obs, rel_to = [], [], [], []
    for i, gb in enumerate(games):
        g = E.Game.from_bytes(gb)
        if g.phase == E.PH["over"]:
            out[i, g.winner] = 1.0
        elif g.is_chance:
            chance.append(i)
        else:
            o, d = g.value_obs()
            plain.append(i), obs.append(o), rel_to.append(d)
    if plain:
        rel = ctl.win(np.stack(obs))
        for k, i in enumerate(plain):
            for r in range(np_):
                out[i, (rel_to[k] + r) % np_] = rel[k, r]
    if chance:
        cg = np.stack([games[i] for i in chance])
        for j, p, v, _, _ in _expand(ctl, venv, cg, np_):
            out[chance[j]] = (p[:, None] * v).sum(0) / p.sum()
    return out
