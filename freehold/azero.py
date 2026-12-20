"""Stage 2: search-guided self-play (expert iteration).

The network from stage 1 plays inside tree search. Every routine decision is made by search, with Gumbel
noise at the root so self-play keeps exploring. Each decision leaves a training example:

    policy target   the improved policy from search: softmax(log prior + Q / tau) over the legal moves,
                    with unvisited moves valued at the network's own forecast (so their prior mass stays);
    value target    a lambda-return over the search's root values for every seat, ending in the winner.

The network is trained toward both with cross-entropy, from a replay buffer of recent games, and the
updated network goes straight back into the search. Trades are still priced by the value head, so a
sharper value head also makes better deals.
"""
from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from . import engine as E
from . import model as M
from .agent import NetController, TradeConfig, choose_responses, choose_trades
from .ppo import rotate_targets
from .search import SearchConfig, Searcher


@dataclass
class AZConfig:
    run: str = "runs/azero"
    init: str = ""
    envs: int = 256
    threads: int = 4
    round_cap: int = 200
    sims: int = 48
    k: int = 8
    tau: float = 0.03
    c_puct: float = 1.5
    leaves: int = 6
    p_players: tuple = (0.2, 0.3, 0.5)
    p_bots: float = 0.2
    bot_mix: tuple = (("shark", 0.5), ("eager", 0.3), ("saver", 0.1), ("random", 0.1))
    gen_samples: int = 24576     # new decisions per iteration
    train_samples: int = 49152   # minibatch rows drawn from replay per iteration
    replay: int = 196608
    minibatch: int = 2048
    lr: float = 6e-5
    lr_end: float = 1e-5
    w_value: float = 1.0
    value_lambda: float = 0.9
    max_grad_norm: float = 1.0
    trade_explore: float = 0.03
    hours: float = 1.75
    seed: int = 1
    resume: bool = False


class Replay:
    """Finished games' decisions in a ring buffer."""

    def __init__(self, cap: int):
        self.cap = cap
        self.obs = np.zeros((cap, E.OBS_DIM), np.float16)
        self.obs2 = np.zeros((cap, E.OBS_DIM), np.float16)  # the same position from another seat
        self.mask = np.zeros((cap, E.NUM_ACTIONS), bool)
        self.pi = np.zeros((cap, E.NUM_ACTIONS), np.float16)
        self.vt = np.zeros((cap, E.MAXP), np.float32)
        self.vt2 = np.zeros((cap, E.MAXP), np.float32)
        self.n = 0
        self.pos = 0

    def add(self, obs, obs2, mask, pi, vt, vt2):
        k = len(obs)
        idx = (self.pos + np.arange(k)) % self.cap
        self.obs[idx], self.obs2[idx], self.mask[idx], self.pi[idx] = obs, obs2, mask, pi
        self.vt[idx], self.vt2[idx] = vt, vt2
        self.pos = (self.pos + k) % self.cap
        self.n = min(self.cap, self.n + k)

    def sample(self, rng, k):
        idx = rng.integers(0, self.n, k)
        return self.obs[idx], self.obs2[idx], self.mask[idx], self.pi[idx], self.vt[idx], self.vt2[idx]


def lambda_targets(values: np.ndarray, outcome: np.ndarray, lam: float) -> np.ndarray:
    """values: (T, 4) one seat's root values in its own relative order; outcome: (4,) one-hot."""
    T = len(values)
    tgt = np.zeros((T, E.MAXP), np.float32)
    acc = outcome.astype(np.float32)
    for t in range(T - 1, -1, -1):
        tgt[t] = acc
        acc = (1 - lam) * values[t] + lam * acc
    return tgt


class ExpertIteration:
    def __init__(self, cfg: AZConfig):
        self.cfg = cfg
        os.makedirs(cfg.run, exist_ok=True)
        self.rng = np.random.default_rng(cfg.seed)
        mx.random.seed(cfg.seed)
        state_path = os.path.join(cfg.run, "state.json")
        self.iter, self.elapsed0, self.samples_total, self.games_total = 0, 0.0, 0, 0
        if cfg.resume and os.path.exists(state_path):
            st = json.load(open(state_path))
            self.net = M.load(os.path.join(cfg.run, "latest.safetensors"))
            self.iter, self.elapsed0 = st["iter"], st["elapsed"]
            self.samples_total, self.games_total = st["samples"], st["games"]
        else:
            self.net = M.load(cfg.init)
        self.net_cfg = self.net.cfg
        mx.eval(self.net.parameters())
        self.ctl = NetController(self.net)
        self.searcher = Searcher(self.ctl, SearchConfig(sims=cfg.sims, k=cfg.k, tau=cfg.tau, c_puct=cfg.c_puct,
                                                        leaves=cfg.leaves, greedy=False), threads=cfg.threads)
        self.trade_cfg = TradeConfig(explore=cfg.trade_explore)
        self.opt = optim.Adam(learning_rate=cfg.lr)
        self._build_train_step()
        self.replay = Replay(cfg.replay)
        self.venv = E.VecEnv(cfg.envs, cfg.threads)
        self.pending: dict[int, list] = defaultdict(list)  # env*4+seat -> [(obs, obs2, rot, mask, pi, value_rel)]
        self.meta = [None] * cfg.envs
        self.stats = defaultdict(lambda: deque(maxlen=2000))
        self.log = open(os.path.join(cfg.run, "log.jsonl"), "a")
        self.new_games(np.arange(cfg.envs))

    # ------------------------------------------------------------------------------------- play

    def new_games(self, envs):
        cfg = self.cfg
        names, probs = zip(*cfg.bot_mix)
        nps, ctrls = [], []
        for e in envs:
            n = int(self.rng.choice([2, 3, 4], p=cfg.p_players))
            if self.rng.random() < cfg.p_bots:
                seat = int(self.rng.integers(n))
                bots = [str(self.rng.choice(names, p=probs)) for _ in range(n)]
                c = [E.bot_ctrl(b) for b in bots]
                c[seat] = 0
                mode, learners = "bots", [seat]
            else:
                c, mode, learners = [0] * n, "self", list(range(n))
            nps.append(n)
            ctrls.append(c + [0] * (E.MAXP - n))
            self.meta[e] = dict(np=n, mode=mode, learners=learners)
            for s in range(E.MAXP):
                self.pending.pop(int(e) * E.MAXP + s, None)
        seeds = self.rng.integers(1, 2**63, len(envs), dtype=np.uint64)
        self.venv.reset(np.asarray(envs), nps, np.array(ctrls), seeds, cfg.round_cap, True)

    def finish(self, envs, info):
        cfg = self.cfg
        for e in envs:
            meta = self.meta[e]
            n, w = meta["np"], int(info[e, 4])
            for s in meta["learners"]:
                rows = self.pending.pop(int(e) * E.MAXP + s, [])
                if meta["mode"] == "bots":
                    self.stats[f"bots_{n}p"].append(float(w == s))
                if not rows:
                    continue
                outcome = np.zeros(E.MAXP, np.float32)
                outcome[(w - s) % n] = 1.0
                obs, obs2, rot, mask, pi, val = (np.stack(x) for x in zip(*rows))
                vt = lambda_targets(val, outcome, cfg.value_lambda)
                vt2 = rotate_targets(vt, rot.astype(np.int8), np.full(len(vt), n, np.int8))
                self.replay.add(obs, obs2, mask, pi, vt, vt2)
                # how well the search's root values forecast the result, for the log
                self.stats["brier_search"].append(float(((val[:, 0] - outcome[0]) ** 2).mean()))
            self.stats[f"rounds_{n}p"].append(int(info[e, 6]))
            self.stats[f"trades_{n}p"].append(int(info[e, 11]))
            self.games_total += 1

    def play(self, target: int) -> tuple[int, float]:
        """Play until `target` new decisions were searched. Returns (decisions, seconds)."""
        t0, made = time.time(), 0
        changed = []
        while made < target:
            info = self.venv.info()
            over = np.flatnonzero(info[:, 0] == E.DK_OVER)
            if len(over):
                self.finish(over, info)
                self.new_games(over)
                info = self.venv.info()
            live = np.flatnonzero(info[:, 0] != E.DK_OVER)
            acts = np.zeros(len(live), np.int32)
            pos = {int(e): k for k, e in enumerate(live)}
            kinds, owners = info[live, 0], info[live, 3]
            mine = owners == 0
            pol = live[mine & (kinds == E.DK_POLICY)]
            if len(pol):
                games = np.stack([self.venv.get_bytes(int(e)) for e in pol])
                out = self.searcher.run(games, self.rng.integers(1, 2**63, len(pol), dtype=np.uint64))
                acts[[pos[int(e)] for e in pol]] = out["action"]
                prior_best = out["prior_logits"].argmax(1)
                changed.append(float((prior_best != out["action"]).mean()))
                seats = info[pol, 2]
                obs2, seat2 = self.venv.obs_other(pol, self.rng)
                for j, e in enumerate(pol):
                    s = int(seats[j])
                    n = self.meta[e]["np"]
                    rel = np.zeros(E.MAXP, np.float32)
                    for r in range(n):
                        rel[r] = out["value"][j, (s + r) % n]
                    self.pending[int(e) * E.MAXP + s].append(
                        (out["root_obs"][j].astype(np.float16), obs2[j].astype(np.float16), (int(seat2[j]) - s) % n,
                         out["root_mask"][j], out["pi"][j].astype(np.float16), rel))
                made += len(pol)
            tr = live[mine & (kinds == E.DK_TRADE)]
            if len(tr):
                counts, offsets, obs, desc = self.venv.trade_obs(tr)
                w = self.ctl.win(obs)
                acts[[pos[int(e)] for e in tr]] = choose_trades(w, counts, offsets, desc, self.trade_cfg, self.rng)
            rs = live[mine & (kinds == E.DK_RESPOND)]
            if len(rs):
                w = self.ctl.win(self.venv.respond_obs(rs))
                acts[[pos[int(e)] for e in rs]] = choose_responses(w, self.trade_cfg)
            self.venv.step(live, acts)
        if changed:
            self.stats["search_changed"].append(float(np.mean(changed)))
        return made, time.time() - t0

    # ------------------------------------------------------------------------------------- learning

    def _build_train_step(self):
        cfg = self.cfg
        net, opt = self.net, self.opt

        def loss_fn(net, obs, obs2, mask, pi, vt, vt2):
            b = obs.shape[0]
            logits, vlog = net(mx.concatenate([obs, obs2], axis=0))
            logits, vlog, vlog2 = logits[:b], vlog[:b], vlog[b:]
            logits = M.masked_logits(logits, mask)
            logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            ploss = -(pi * mx.where(mask, logp, 0.0)).sum(-1).mean()
            # entropy of the target, so the policy loss reads as a KL divergence in the log
            tent = -(pi * mx.where(pi > 0, mx.log(mx.maximum(pi, 1e-12)), 0.0)).sum(-1).mean()
            vlogp = vlog - mx.logsumexp(vlog, axis=-1, keepdims=True)
            vloss = -(vt * mx.where(vt > 0, vlogp, 0.0)).sum(-1).mean()
            vlogp2 = vlog2 - mx.logsumexp(vlog2, axis=-1, keepdims=True)
            vloss2 = -(vt2 * mx.where(vt2 > 0, vlogp2, 0.0)).sum(-1).mean()
            return ploss + cfg.w_value * 0.5 * (vloss + vloss2), (ploss - tent, vloss)

        lg = nn.value_and_grad(net, loss_fn)
        state = [net.state, opt.state]

        @partial(mx.compile, inputs=state, outputs=state)
        def step(obs, obs2, mask, pi, vt, vt2):
            (loss, aux), grads = lg(net, obs, obs2, mask, pi, vt, vt2)
            grads, gnorm = optim.clip_grad_norm(grads, cfg.max_grad_norm)
            opt.update(net, grads)
            return loss, aux, gnorm

        self.train_step = step

    def learn(self, lr: float):
        cfg = self.cfg
        self.opt.learning_rate = lr
        logs = []
        for _ in range(max(1, cfg.train_samples // cfg.minibatch)):
            obs, obs2, mask, pi, vt, vt2 = self.replay.sample(self.rng, cfg.minibatch)
            pi = pi.astype(np.float32)
            pi /= np.maximum(pi.sum(1, keepdims=True), 1e-6)
            loss, (kl, vloss), gn = self.train_step(mx.array(obs.astype(np.float32)), mx.array(obs2.astype(np.float32)),
                                                    mx.array(mask), mx.array(pi), mx.array(vt), mx.array(vt2))
            mx.eval(loss, kl, vloss, gn)
            logs.append([float(loss), float(kl), float(vloss), float(gn)])
        return np.mean(logs, axis=0)

    def save(self):
        M.save(self.net, os.path.join(self.cfg.run, "latest.safetensors"), {"iter": self.iter, "stage": "azero"})
        st = dict(iter=self.iter, elapsed=self.elapsed, samples=self.samples_total, games=self.games_total,
                  config=asdict(self.cfg))
        with open(os.path.join(self.cfg.run, "state.json"), "w") as f:
            json.dump(st, f, indent=1, default=str)

    def run(self):
        cfg = self.cfg
        t_start = time.time()
        self.elapsed = self.elapsed0
        while True:
            self.elapsed = self.elapsed0 + time.time() - t_start
            frac = self.elapsed / (cfg.hours * 3600)
            if frac >= 1:
                break
            made, t_play = self.play(cfg.gen_samples)
            self.samples_total += made
            if self.replay.n < min(cfg.replay, 4 * cfg.minibatch):
                continue
            lr = cfg.lr_end + 0.5 * (cfg.lr - cfg.lr_end) * (1 + math.cos(math.pi * min(1.0, frac)))
            t1 = time.time()
            loss, kl, vloss, gn = self.learn(lr)
            t_learn = time.time() - t1
            self.iter += 1
            self.elapsed = self.elapsed0 + time.time() - t_start
            row = dict(iter=self.iter, hours=self.elapsed / 3600, samples=self.samples_total, games=self.games_total,
                       replay=self.replay.n, lr=lr, loss=loss, policy_kl=kl, vloss=vloss, gnorm=gn,
                       dps=made / t_play, t_play=t_play, t_learn=t_learn)
            for k, v in self.stats.items():
                if len(v):
                    row[k] = float(np.mean(v))
            self.log.write(json.dumps(row) + "\n")
            self.log.flush()
            print(f"it{self.iter:4d} {row['hours']:5.2f}h games={self.games_total} dps={made / t_play:5.0f} "
                  f"learn={t_learn:4.1f}s kl={kl:.3f} vloss={vloss:.3f} changed={row.get('search_changed', 0):.3f} "
                  f"brier={row.get('brier_search', 0):.3f} rounds4={row.get('rounds_4p', 0):.0f} "
                  f"trades4={row.get('trades_4p', 0):.1f} | "
                  + " ".join(f"{k}={row[k]:.3f}" for k in ("bots_2p", "bots_3p", "bots_4p") if k in row), flush=True)
            self.save()
            if self.iter % 5 == 0:
                M.save(self.net, os.path.join(cfg.run, f"iter_{self.iter:04d}.safetensors"), {"iter": self.iter})
        self.save()
        M.save(self.net, os.path.join(cfg.run, f"iter_{self.iter:04d}.safetensors"), {"iter": self.iter})
