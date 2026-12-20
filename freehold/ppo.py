"""Stage 1: self-play with PPO.

Every game draws a table size (2, 3 or 4 players) and a kind of opposition: the current network in every
seat, past snapshots of it, or scripted bots. The only reward is winning. The network's own win forecast
is the critic: advantages are GAE over the forecast for the deciding player, and the forecast for every
seat is trained toward lambda-returns that end in who actually won.

Games last hundreds of decisions, much longer than one update's worth of play, so trajectories are cut
at each update and bootstrapped from the forecast at the cut. The last decision before the cut carries
over and starts the next segment.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from . import engine as E
from . import model as M
from .agent import NetController, TradeConfig, serve
from .partner import PartnerModel


@dataclass
class PPOConfig:
    run: str = "runs/ppo"
    envs: int = 768
    threads: int = 5
    round_cap: int = 200
    batch: int = 32768
    epochs: int = 2
    minibatch: int = 2048
    lr: float = 3e-4
    lr_end: float = 3e-5
    warmup_updates: int = 5
    clip: float = 0.2
    ent: float = 0.01
    ent_end: float = 0.002
    vf: float = 0.5
    gae_lambda: float = 0.95
    value_lambda: float = 0.95
    max_grad_norm: float = 1.0
    p_players: tuple = (0.2, 0.3, 0.5)
    p_self: float = 0.6
    p_pool: float = 0.25
    bot_mix: tuple = (("shark", 0.5), ("eager", 0.3), ("saver", 0.1), ("random", 0.1))
    snapshot_every: int = 10
    pool_max: int = 16
    pool_slots: int = 2
    hours: float = 4.5
    max_updates: int = 1_000_000
    seed: int = 0
    trade_explore: float = 0.05
    other_view: bool = True  # also fit the forecast as a random other seat sees each position
    partners: str = ""  # partner model used when proposing deals to scripted bots (partner.py)
    net: dict = field(default_factory=dict)
    init: str = ""
    resume: bool = False


class Buffer:
    """Learner decisions, with their trajectory keys, in collection order."""

    def __init__(self, cap: int):
        self.cap = cap
        self.obs = np.zeros((cap, E.OBS_DIM), np.float16)
        self.mask = np.zeros((cap, E.NUM_ACTIONS), bool)
        self.act = np.zeros(cap, np.int32)
        self.logp = np.zeros(cap, np.float32)
        self.win = np.zeros((cap, E.MAXP), np.float32)
        self.obs2 = np.zeros((cap, E.OBS_DIM), np.float16)  # the same position from another seat
        self.rot = np.zeros(cap, np.int8)                   # that seat, relative to the decider
        self.npl = np.full(cap, 2, np.int8)
        self.n = 0

    def add(self, obs, mask, act, logp, win, obs2=None, rot=None, npl=None) -> np.ndarray:
        k = len(act)
        if self.n + k > self.cap:
            raise RuntimeError("buffer overflow")
        s = slice(self.n, self.n + k)
        self.obs[s], self.mask[s], self.act[s], self.logp[s], self.win[s] = obs, mask, act, logp, win
        if obs2 is not None:
            self.obs2[s], self.rot[s], self.npl[s] = obs2, rot, npl
        else:
            self.obs2[s], self.rot[s] = obs, 0
        self.n += k
        return np.arange(s.start, s.stop)

    def take(self, rows: np.ndarray) -> dict:
        return dict(obs=self.obs[rows].copy(), mask=self.mask[rows].copy(), act=self.act[rows].copy(),
                    logp=self.logp[rows].copy(), win=self.win[rows].copy(), obs2=self.obs2[rows].copy(),
                    rot=self.rot[rows].copy(), npl=self.npl[rows].copy())


def rotate_targets(vt: np.ndarray, rot: np.ndarray, npl: np.ndarray) -> np.ndarray:
    """Targets relative to the decider -> relative to the seat `rot` places after it."""
    out = np.zeros_like(vt)
    for n in np.unique(npl):
        m = npl == n
        k = np.arange(n)
        out[np.ix_(m, k)] = vt[np.flatnonzero(m)[:, None], (rot[m, None].astype(np.int64) + k[None, :]) % n]
    return out


def segment_targets(win: np.ndarray, boot: np.ndarray, lam_a: float, lam_v: float):
    """Advantages for the deciding seat (column 0) and lambda-return targets for every seat.

    win: (T, 4) forecasts along one player's decisions; boot: (4,) the outcome or the forecast after.
    """
    T = len(win)
    adv = np.zeros(T, np.float32)
    tgt = np.zeros((T, E.MAXP), np.float32)
    acc_a, nxt, acc_v = 0.0, float(boot[0]), boot.astype(np.float32)
    for t in range(T - 1, -1, -1):
        delta = nxt - win[t, 0]
        acc_a = delta + lam_a * acc_a
        adv[t] = acc_a
        nxt = win[t, 0]
        tgt[t] = acc_v
        acc_v = (1 - lam_v) * win[t] + lam_v * acc_v
    return adv, tgt


class Trainer:
    def __init__(self, cfg: PPOConfig):
        self.cfg = cfg
        os.makedirs(cfg.run, exist_ok=True)
        os.makedirs(os.path.join(cfg.run, "pool"), exist_ok=True)
        self.rng = np.random.default_rng(cfg.seed)
        mx.random.seed(cfg.seed)
        self.net = M.Net(M.NetConfig(**cfg.net))
        self.update_i, self.elapsed0, self.samples_total, self.games_total = 0, 0.0, 0, 0
        state_path = os.path.join(cfg.run, "state.json")
        if cfg.resume and os.path.exists(state_path):
            st = json.load(open(state_path))
            M.load_into(self.net, os.path.join(cfg.run, "latest.safetensors"))
            self.update_i, self.elapsed0 = st["update"], st["elapsed"]
            self.samples_total, self.games_total = st["samples"], st["games"]
            self.pool = [(int(s), os.path.join(cfg.run, "pool", f"snap_{int(s):05d}.safetensors")) for s in st["pool"]]
            print(f"resumed at update {self.update_i}, {self.elapsed0 / 3600:.2f} h")
        else:
            if cfg.init:
                M.load_into(self.net, cfg.init)
            self.pool = []
        self.warm_from = self.update_i  # the optimizer state is not saved: warm up again after a resume
        mx.eval(self.net.parameters())
        print(f"network: {self.net.num_params():,} parameters")
        self.opt = optim.Adam(learning_rate=cfg.lr)
        self.ctrl = {0: NetController(self.net)}
        self.slot_nets = []
        for k in range(cfg.pool_slots):
            n = M.Net(M.NetConfig(**cfg.net))
            mx.eval(n.parameters())
            self.slot_nets.append(n)
            self.ctrl[1 + k] = NetController(n)
        self.slot_loaded = [-1] * cfg.pool_slots
        self.trade_cfg = TradeConfig(explore=cfg.trade_explore)
        self.partners = PartnerModel.load(cfg.partners) if cfg.partners else None
        self.venv = E.VecEnv(cfg.envs, cfg.threads)
        self.buf = Buffer(cfg.batch + cfg.envs * E.MAXP + 4096)
        self.traj: dict[int, list[int]] = defaultdict(list)  # key env*4+seat -> buffer rows
        self.done_segments: list[tuple[np.ndarray, np.ndarray]] = []  # (rows, outcome vector)
        self.env_meta = [None] * cfg.envs
        self.stats = defaultdict(lambda: deque(maxlen=3000))
        self.log = open(os.path.join(cfg.run, "log.jsonl"), "a")
        self._build_train_step()
        for k in range(cfg.pool_slots):
            self.refresh_slot(k)
        self.new_games(np.arange(cfg.envs))

    # ------------------------------------------------------------------------------------- games

    def refresh_slot(self, k: int):
        if not self.pool:
            return
        recent = self.pool[-8:]
        sid, path = recent[self.rng.integers(len(recent))] if self.rng.random() < 0.7 else self.pool[
            self.rng.integers(len(self.pool))]
        M.load_into(self.slot_nets[k], path)
        mx.eval(self.slot_nets[k].parameters())
        self.slot_loaded[k] = sid

    def new_games(self, envs: np.ndarray):
        cfg = self.cfg
        names, probs = zip(*cfg.bot_mix)
        nps, ctrls = [], []
        for e in envs:
            n = int(self.rng.choice([2, 3, 4], p=cfg.p_players))
            r = self.rng.random()
            seat = int(self.rng.integers(n))
            if r < cfg.p_self or (r < cfg.p_self + cfg.p_pool and not self.pool):
                c, mode, opp = [0] * n, "self", "self"
            elif r < cfg.p_self + cfg.p_pool:
                slot = 1 + int(self.rng.integers(cfg.pool_slots))
                c, mode, opp = [slot] * n, "pool", f"snap{self.slot_loaded[slot - 1]}"
                c[seat] = 0
            else:
                bots = [str(self.rng.choice(names, p=probs)) for _ in range(n)]
                c = [E.bot_ctrl(b) for b in bots]
                c[seat] = 0
                mode, opp = "bots", ",".join(sorted(b for i, b in enumerate(bots) if i != seat))
            nps.append(n)
            ctrls.append(c + [0] * (E.MAXP - n))
            self.env_meta[e] = dict(np=n, mode=mode, opp=opp, learners=[s for s in range(n) if c[s] == 0])
        seeds = self.rng.integers(1, 2**63, len(envs), dtype=np.uint64)
        self.venv.reset(envs, nps, np.array(ctrls), seeds, cfg.round_cap, True)

    def finish_games(self, envs: np.ndarray, info: np.ndarray):
        for k, e in enumerate(envs):
            meta = self.env_meta[e]
            n, w = meta["np"], int(info[e, 4])
            for s in meta["learners"]:
                key = e * E.MAXP + s
                rows = self.traj.pop(key, [])
                outcome = np.zeros(E.MAXP, np.float32)
                outcome[(w - s) % n] = 1.0
                if rows:
                    self.done_segments.append((np.array(rows), outcome))
                if meta["mode"] != "self":
                    self.stats[f"win_{meta['mode']}_{n}p"].append(float(w == s))
                    if meta["mode"] == "bots":
                        self.stats[f"win_bots_{n}p_{meta['opp']}"].append(float(w == s))
            self.stats[f"rounds_{n}p"].append(int(info[e, 6]))
            self.stats[f"trades_{n}p"].append(int(info[e, 11]))
            self.stats[f"capped_{n}p"].append(int(info[e, 8]))
            self.games_total += 1

    def collect(self):
        cfg = self.cfg
        t0 = time.time()
        decisions = 0
        while self.buf.n < cfg.batch:
            info = self.venv.info()
            over = np.flatnonzero(info[:, 0] == E.DK_OVER)
            if len(over):
                self.finish_games(over, info)
                self.new_games(over)
                info = self.venv.info()
            live = np.flatnonzero(info[:, 0] != E.DK_OVER)
            acts, rec = serve(self.venv, info, live, self.ctrl, self.rng, self.trade_cfg, record=0,
                              other_view=cfg.other_view, partners=self.partners)
            if rec is not None:
                if cfg.other_view:
                    rot = (rec["seat2"] - rec["seat"]) % rec["np"]
                    rows = self.buf.add(rec["obs"], rec["mask"], rec["act"], rec["logp"], rec["win"], rec["obs2"],
                                        rot, rec["np"])
                else:
                    rows = self.buf.add(rec["obs"], rec["mask"], rec["act"], rec["logp"], rec["win"])
                for e, s, r in zip(rec["env"], rec["seat"], rows):
                    self.traj[int(e) * E.MAXP + int(s)].append(int(r))
                decisions += len(rows)
            self.venv.step(live, acts)
        return decisions, time.time() - t0

    # ------------------------------------------------------------------------------------- learning

    def _build_train_step(self):
        cfg = self.cfg
        net, opt = self.net, self.opt

        def loss_fn(net, obs, obs2, mask, act, old_logp, adv, vt, vt2, ent_coef):
            b = obs.shape[0]
            logits, vlog = net(mx.concatenate([obs, obs2], axis=0))
            logits, vlog, vlog2 = logits[:b], vlog[:b], vlog[b:]
            logits = M.masked_logits(logits, mask)
            logp_all = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            logp = mx.take_along_axis(logp_all, act[:, None], axis=-1)[:, 0]
            ratio = mx.exp(logp - old_logp)
            pg = -mx.minimum(ratio * adv, mx.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv).mean()
            p = mx.exp(logp_all)
            ent = -(p * mx.where(mask, logp_all, 0.0)).sum(-1).mean()
            vlogp = vlog - mx.logsumexp(vlog, axis=-1, keepdims=True)
            vloss = -(vt * mx.where(vt > 0, vlogp, 0.0)).sum(-1).mean()
            vlogp2 = vlog2 - mx.logsumexp(vlog2, axis=-1, keepdims=True)
            vloss2 = -(vt2 * mx.where(vt2 > 0, vlogp2, 0.0)).sum(-1).mean()
            kl = (old_logp - logp).mean()
            clipfrac = (mx.abs(ratio - 1) > cfg.clip).astype(mx.float32).mean()
            return pg + cfg.vf * 0.5 * (vloss + vloss2) - ent_coef * ent, (pg, vloss, ent, kl, clipfrac, vloss2)

        lg = nn.value_and_grad(net, loss_fn)
        state = [net.state, opt.state]

        @partial(mx.compile, inputs=state, outputs=state)
        def step(obs, obs2, mask, act, old_logp, adv, vt, vt2, ent_coef):
            (loss, aux), grads = lg(net, obs, obs2, mask, act, old_logp, adv, vt, vt2, ent_coef)
            grads, gnorm = optim.clip_grad_norm(grads, cfg.max_grad_norm)
            opt.update(net, grads)
            return loss, aux, gnorm

        self.train_step = step

    def schedule(self, frac: float):
        cfg = self.cfg
        lr = cfg.lr_end + 0.5 * (cfg.lr - cfg.lr_end) * (1 + math.cos(math.pi * min(1.0, frac)))
        if self.update_i - self.warm_from < cfg.warmup_updates:
            lr *= (self.update_i - self.warm_from + 1) / cfg.warmup_updates
        ent = cfg.ent + (cfg.ent_end - cfg.ent) * min(1.0, frac)
        return lr, ent

    def build_batch(self):
        cfg = self.cfg
        rows_all, adv_all, tgt_all = [], [], []
        win = self.buf.win
        for rows, outcome in self.done_segments:
            a, t = segment_targets(win[rows], outcome, cfg.gae_lambda, cfg.value_lambda)
            rows_all.append(rows), adv_all.append(a), tgt_all.append(t)
        carry = {}
        for key, rows in self.traj.items():
            if len(rows) >= 2:
                r = np.array(rows[:-1])
                a, t = segment_targets(win[r], win[rows[-1]], cfg.gae_lambda, cfg.value_lambda)
                rows_all.append(r), adv_all.append(a), tgt_all.append(t)
            carry[key] = rows[-1]
        rows = np.concatenate(rows_all)
        batch = self.buf.take(rows)
        batch["adv"] = np.concatenate(adv_all)
        batch["vt"] = np.concatenate(tgt_all)
        batch["vt2"] = rotate_targets(batch["vt"], batch["rot"], batch["npl"])
        # Brier score of the forecast against finished games, for the log.
        fin = [(r, o) for r, o in self.done_segments]
        if fin:
            p = np.concatenate([win[r, 0] for r, _ in fin])
            y = np.concatenate([np.full(len(r), o[0]) for r, o in fin])
            self.stats["brier"].append(float(((p - y) ** 2).mean()))
        # Start the next buffer with the carried-over decisions.
        keys = list(carry)
        keep = self.buf.take(np.array([carry[k] for k in keys], dtype=np.int64)) if keys else None
        self.buf.n = 0
        self.traj = defaultdict(list)
        self.done_segments = []
        if keep is not None:
            new_rows = self.buf.add(keep["obs"], keep["mask"], keep["act"], keep["logp"], keep["win"], keep["obs2"],
                                    keep["rot"], keep["npl"])
            for k, r in zip(keys, new_rows):
                self.traj[k].append(int(r))
        return batch

    def learn(self, batch, lr, ent_coef):
        cfg = self.cfg
        self.opt.learning_rate = lr
        n = len(batch["act"])
        adv = batch["adv"]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        logs = []
        for _ in range(cfg.epochs):
            perm = self.rng.permutation(n)
            for s in range(0, n - cfg.minibatch // 2, cfg.minibatch):
                idx = perm[s:s + cfg.minibatch]
                if len(idx) < cfg.minibatch:  # keep one compiled shape
                    idx = np.concatenate([idx, perm[:cfg.minibatch - len(idx)]])
                loss, aux, gn = self.train_step(
                    mx.array(batch["obs"][idx].astype(np.float32)), mx.array(batch["obs2"][idx].astype(np.float32)),
                    mx.array(batch["mask"][idx]), mx.array(batch["act"][idx]), mx.array(batch["logp"][idx]),
                    mx.array(adv[idx]), mx.array(batch["vt"][idx]), mx.array(batch["vt2"][idx]),
                    mx.array(ent_coef, mx.float32))
                mx.eval(loss, aux, gn)
                logs.append([float(loss)] + [float(x) for x in aux] + [float(gn)])
        return np.mean(logs, axis=0)

    # ------------------------------------------------------------------------------------- loop

    def save(self):
        cfg = self.cfg
        path = os.path.join(cfg.run, "latest.safetensors")
        M.save(self.net, path, {"update": self.update_i})
        st = dict(update=self.update_i, elapsed=self.elapsed, samples=self.samples_total, games=self.games_total,
                  pool=[s for s, _ in self.pool], config=asdict(cfg))
        with open(os.path.join(cfg.run, "state.json"), "w") as f:
            json.dump(st, f, indent=1, default=str)

    def snapshot(self):
        cfg = self.cfg
        sid = self.update_i
        path = os.path.join(cfg.run, "pool", f"snap_{sid:05d}.safetensors")
        M.save(self.net, path, {"update": sid})
        self.pool.append((sid, path))
        if len(self.pool) > cfg.pool_max:  # keep the first, thin the middle
            drop = self.pool.pop(1 + int(self.rng.integers(len(self.pool) - 2)))
            if drop[0] not in self.slot_loaded:
                for ext in ("", ".json"):
                    if os.path.exists(drop[1] + ext):
                        os.remove(drop[1] + ext)
        shutil.copy(path, os.path.join(cfg.run, f"ckpt_{sid:05d}.safetensors"))
        shutil.copy(path + ".json", os.path.join(cfg.run, f"ckpt_{sid:05d}.safetensors.json"))

    def run(self):
        cfg = self.cfg
        t_start = time.time()
        if not self.pool:
            self.snapshot()
        while self.update_i < cfg.max_updates:
            self.elapsed = self.elapsed0 + time.time() - t_start
            frac = self.elapsed / (cfg.hours * 3600)
            if frac >= 1:
                break
            decisions, t_col = self.collect()
            batch = self.build_batch()
            lr, ent_coef = self.schedule(frac)
            t1 = time.time()
            loss, pg, vloss, ent, kl, clipfrac, vloss2, gnorm = self.learn(batch, lr, ent_coef)
            t_learn = time.time() - t1
            self.update_i += 1
            self.samples_total += len(batch["act"])
            if self.update_i % cfg.snapshot_every == 0:
                self.snapshot()
                self.refresh_slot(int(self.rng.integers(cfg.pool_slots)))
            elif self.update_i % 3 == 0:
                self.refresh_slot(int(self.rng.integers(cfg.pool_slots)))
            self.elapsed = self.elapsed0 + time.time() - t_start
            row = dict(update=self.update_i, hours=self.elapsed / 3600, samples=self.samples_total,
                       games=self.games_total, lr=lr, ent_coef=ent_coef, loss=loss, pg=pg, vloss=vloss, vloss2=vloss2,
                       entropy=ent, kl=kl, clipfrac=clipfrac, gnorm=gnorm, batch=len(batch["act"]),
                       dps=decisions / t_col, t_collect=t_col, t_learn=t_learn)
            for k, v in self.stats.items():
                if len(v):
                    row[k] = float(np.mean(v))
                    if k.startswith("win_"):
                        row[k + "_n"] = len(v)
            self.log.write(json.dumps(row) + "\n")
            self.log.flush()
            if self.update_i % 1 == 0:
                w = " ".join(f"{k[4:]}={row[k]:.3f}" for k in sorted(row) if k.startswith("win_") and
                             not k.endswith("_n") and k.count("_") == 2)
                print(f"u{self.update_i:4d} {self.elapsed / 3600:5.2f}h games={self.games_total} "
                      f"dps={decisions / t_col:6.0f} learn={t_learn:4.1f}s ent={ent:.3f} kl={kl:.4f} "
                      f"vloss={vloss:.3f}/{vloss2:.3f} brier={row.get('brier', 0):.3f} "
                      f"rounds4={row.get('rounds_4p', 0):.0f} trades4={row.get('trades_4p', 0):.1f} | {w}",
                      flush=True)
            if self.update_i % 5 == 0:
                self.save()
        self.save()
        self.snapshot()
