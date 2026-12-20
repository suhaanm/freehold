"""Batched tree search over many positions at once (engine/search.h does the tree work)."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass

import numpy as np

from . import engine as E
from .agent import NetController

lib = E.lib
_vp, _i32p, _u8p, _f32p, _u64p = E._vp, E._i32p, E._u8p, E._f32p, E._u64p
E._sig("search_create", _vp, ctypes.c_int)
E._sig("search_free", None, _vp)
E._sig("search_config", None, _vp, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int,
       ctypes.c_int)
E._sig("search_root_obs", None, _vp, ctypes.c_int, _u8p, _f32p, _u8p)
E._sig("search_start", None, _vp, ctypes.c_int, _u8p, _f32p, _f32p, _u64p)
E._sig("search_collect", ctypes.c_int, _vp, ctypes.c_int, _f32p, _u8p)
E._sig("search_feed", None, _vp, ctypes.c_int, _f32p, _f32p)
E._sig("search_results", None, _vp, _i32p, _f32p, _f32p, _i32p, _f32p, _i32p)


@dataclass
class SearchConfig:
    sims: int = 64
    k: int = 8
    tau: float = 0.03
    c_puct: float = 1.5
    leaves: int = 4
    greedy: bool = True
    cap: int = 8192


class Searcher:
    def __init__(self, ctl: NetController, cfg: SearchConfig | None = None, threads: int = 4):
        self.ctl = ctl
        self.cfg = cfg or SearchConfig()
        self.ptr = lib.search_create(threads)
        c = self.cfg
        lib.search_config(self.ptr, c.sims, c.k, c.tau, c.c_puct, c.leaves, int(c.greedy))
        self.obs = np.zeros((c.cap, E.OBS_DIM), np.float32)
        self.mask = np.zeros((c.cap, E.NUM_ACTIONS), np.uint8)
        self.evals = 0

    def __del__(self):
        if getattr(self, "ptr", None):
            lib.search_free(self.ptr)
            self.ptr = None

    def run(self, games: np.ndarray, seeds: np.ndarray) -> dict:
        """games: (n, GAME_BYTES) raw states, each waiting on a policy decision."""
        n = len(games)
        games = np.ascontiguousarray(games, np.uint8)
        seeds = np.ascontiguousarray(seeds, np.uint64)
        obs = np.zeros((n, E.OBS_DIM), np.float32)
        mask = np.zeros((n, E.NUM_ACTIONS), np.uint8)
        lib.search_root_obs(self.ptr, n, games.ctypes.data_as(_u8p), obs.ctypes.data_as(_f32p),
                            mask.ctypes.data_as(_u8p))
        logits, win = self.ctl.evaluate(obs, mask.astype(bool))
        logits = np.ascontiguousarray(logits, np.float32)
        win = np.ascontiguousarray(win, np.float32)
        lib.search_start(self.ptr, n, games.ctypes.data_as(_u8p), logits.ctypes.data_as(_f32p),
                         win.ctypes.data_as(_f32p), seeds.ctypes.data_as(_u64p))
        self.evals += n
        for _ in range(100000):
            m = lib.search_collect(self.ptr, self.cfg.cap, self.obs.ctypes.data_as(_f32p),
                                   self.mask.ctypes.data_as(_u8p))
            if m < 0:
                break
            if m == 0:
                lib.search_feed(self.ptr, 0, self.obs.ctypes.data_as(_f32p), self.obs.ctypes.data_as(_f32p))
                continue
            lo, wi = self.ctl.evaluate(self.obs[:m], self.mask[:m].astype(bool))
            lo = np.ascontiguousarray(lo, np.float32)
            wi = np.ascontiguousarray(wi, np.float32)
            lib.search_feed(self.ptr, m, lo.ctypes.data_as(_f32p), wi.ctypes.data_as(_f32p))
            self.evals += m
        out = dict(action=np.zeros(n, np.int32), pi=np.zeros((n, E.NUM_ACTIONS), np.float32),
                   q=np.zeros((n, E.NUM_ACTIONS), np.float32), visits=np.zeros((n, E.NUM_ACTIONS), np.int32),
                   value=np.zeros((n, E.MAXP), np.float32), nodes=np.zeros(n, np.int32))
        lib.search_results(self.ptr, out["action"].ctypes.data_as(_i32p), out["pi"].ctypes.data_as(_f32p),
                           out["q"].ctypes.data_as(_f32p), out["visits"].ctypes.data_as(_i32p),
                           out["value"].ctypes.data_as(_f32p), out["nodes"].ctypes.data_as(_i32p))
        out["prior_logits"], out["root_win"], out["root_obs"], out["root_mask"] = logits, win, obs, mask.astype(bool)
        return out
