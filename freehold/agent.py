"""Networks as players: move sampling, and trades priced by the network's own win forecasts.

Routine decisions (buy, bid, build, mortgage, the Lockup) come from the policy head. Trades come from
the value head. For each candidate deal the engine writes the position after the deal; one batched
forward pass forecasts every seat's chance of winning in each. The proposer offers the deal that raises
its own chance the most among those that also raise the partner's, so the partner should accept. The
partner then decides with its own forward pass: accept if the deal raises its chance of winning.

With two players no deal can raise both chances, since they sum to one. With three or four, two players
can both gain at the expense of those not in the deal, which is what deal-making in this genre is about.
"""
from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from . import engine as E
from .model import Net, masked_logits
from .partner import PartnerModel, accept_probs


def bucket(n: int) -> int:
    return max(64, 1 << (n - 1).bit_length())


class NetController:
    """A network with compiled forward passes for batched play."""

    def __init__(self, net: Net):
        self.net = net

        def fwd(obs, mask, gumbel, temp):
            logits, vlog = net(obs)
            logits = masked_logits(logits, mask)
            logp_all = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            act = mx.argmax(logits / temp + gumbel, axis=-1)
            logp = mx.take_along_axis(logp_all, act[:, None], axis=-1)[:, 0]
            return act, logp, mx.softmax(vlog, axis=-1), logp_all

        def val(obs):
            return mx.softmax(net(obs)[1], axis=-1)

        def evaluate(obs, mask):
            logits, vlog = net(obs)
            return masked_logits(logits, mask), mx.softmax(vlog, axis=-1)

        self._fwd = mx.compile(fwd, inputs=[net.state])
        self._eval = mx.compile(evaluate, inputs=[net.state])
        self._val = mx.compile(val, inputs=[net.state])

    def act(self, obs: np.ndarray, mask: np.ndarray, rng: np.random.Generator, greedy: bool = False,
            temp: float = 1.0, return_probs: bool = False):
        """Sample actions. Returns actions, log-probs, win-probability vectors (relative seats)."""
        n = obs.shape[0]
        b = bucket(n)
        o = np.zeros((b, E.OBS_DIM), np.float32)
        o[:n] = obs
        m = np.zeros((b, E.NUM_ACTIONS), bool)
        m[:n] = mask
        m[n:, 0] = True
        g = np.zeros((b, E.NUM_ACTIONS), np.float32) if greedy else rng.gumbel(size=(b, E.NUM_ACTIONS)).astype(
            np.float32)
        act, logp, win, logp_all = self._fwd(mx.array(o), mx.array(m), mx.array(g), mx.array(temp, mx.float32))
        out = (np.array(act[:n]), np.array(logp[:n]), np.array(win[:n]))
        if return_probs:
            out = out + (np.exp(np.array(logp_all[:n])),)
        return out

    def evaluate(self, obs: np.ndarray, mask: np.ndarray):
        """Masked logits and win-probability vectors, in chunks."""
        lo, wi = [], []
        for s in range(0, obs.shape[0], 4096):
            n = min(4096, obs.shape[0] - s)
            b = bucket(n)
            o = np.zeros((b, E.OBS_DIM), np.float32)
            o[:n] = obs[s:s + n]
            m = np.zeros((b, E.NUM_ACTIONS), bool)
            m[:n] = mask[s:s + n]
            m[n:, 0] = True
            l, w = self._eval(mx.array(o), mx.array(m))
            lo.append(np.array(l[:n]))
            wi.append(np.array(w[:n]))
        return np.concatenate(lo), np.concatenate(wi)

    def win(self, obs: np.ndarray) -> np.ndarray:
        """Win-probability vectors for a batch of observations, in chunks."""
        out = []
        for s in range(0, obs.shape[0], 4096):
            chunk = obs[s:s + 4096]
            n = chunk.shape[0]
            b = bucket(n)
            o = np.zeros((b, E.OBS_DIM), np.float32)
            o[:n] = chunk
            out.append(np.array(self._val(mx.array(o))[:n]))
        return np.concatenate(out) if out else np.zeros((0, E.MAXP), np.float32)


@dataclass
class TradeConfig:
    me_margin: float = 0.01        # the proposer wants at least this much more chance of winning
    # and forecasts the partner loses at most this much. Requiring the partner to gain (+0.004, used in
    # stages 1 and 2) costs ~7 points of win rate against the shark bot, which accepts deals the forecast
    # rates as bad for it; against copies of the network -0.05 is level with +0.004.
    partner_margin: float = -0.05
    accept_margin: float = 0.002   # a partner accepts if its own forecast rises by this much
    explore: float = 0.0           # in training: chance of proposing a random deal the partner would accept


def choose_trades(win: np.ndarray, counts: np.ndarray, offsets: np.ndarray, desc: np.ndarray, cfg: TradeConfig,
                  rng: np.random.Generator | None = None, details: list | None = None,
                  accept: np.ndarray | None = None) -> np.ndarray:
    """Pick one candidate per env (or -1). win rows follow trade_obs: base row, then candidates.

    accept: optional chance that each candidate is accepted (one per candidate, as desc; NaN where
    unknown), from a partner model. Where it is known the partner is a scripted bot that decides for
    itself, so the partner margin does not apply and the deal is scored by its expected gain."""
    choice = np.full(len(counts), -1, np.int32)
    d0 = 0
    for j, (c, off) in enumerate(zip(counts, offsets)):
        if c == 0:
            continue
        base = win[off]
        cand = win[off + 1:off + 1 + c]
        rel = desc[d0:d0 + c, 1]
        g_me = cand[:, 0] - base[0]
        g_pa = cand[np.arange(c), rel] - base[rel]
        ok = (g_pa >= cfg.partner_margin) & (g_me >= cfg.me_margin)
        score = g_me.copy()
        if accept is not None:
            pa = accept[d0:d0 + c]
            known = ~np.isnan(pa)
            ok = np.where(known, g_me >= cfg.me_margin, ok)
            score = np.where(known, np.nan_to_num(pa) * g_me, g_me)
        if rng is not None and cfg.explore > 0 and rng.random() < cfg.explore:
            pool = np.flatnonzero(g_pa >= cfg.partner_margin)
            if len(pool):
                choice[j] = rng.choice(pool)
        elif ok.any():
            choice[j] = int(np.flatnonzero(ok)[np.argmax(score[ok])])
        if details is not None:
            details.append(dict(g_me=g_me, g_partner=g_pa, desc=desc[d0:d0 + c].copy(), choice=int(choice[j])))
        d0 += c
    return choice


def choose_responses(win: np.ndarray, cfg: TradeConfig) -> np.ndarray:
    """win has rows [before, after] per env from the partner's view."""
    before, after = win[0::2, 0], win[1::2, 0]
    return (after - before >= cfg.accept_margin).astype(np.int32)


def serve(venv: E.VecEnv, info: np.ndarray, live: np.ndarray, ctrls: dict[int, NetController],
          rng: np.random.Generator, trade_cfg: TradeConfig, greedy: bool = False, temp: float = 1.0,
          record: int | None = None, other_view: bool = False, partners: PartnerModel | None = None):
    """Decide every pending external decision in `live` envs. Returns (actions, recorded policy rows).

    record: controller id whose policy decisions should be returned for training (obs, mask, act, logp, win).
    other_view: also return each recorded position as a random other seat sees it (obs2, seat2, np).
    partners: model of how scripted bots answer offers, used when proposing to them (see partner.py).
    """
    acts = np.zeros(len(live), np.int32)
    pos = {int(e): k for k, e in enumerate(live)}
    rec = None
    kinds, owners = info[live, 0], info[live, 3]
    for c, ctl in ctrls.items():
        mine = owners == c
        pol = live[mine & (kinds == E.DK_POLICY)]
        if len(pol):
            obs, mask = venv.obs(pol)
            a, lp, w = ctl.act(obs, mask, rng, greedy=greedy, temp=temp)
            acts[[pos[int(e)] for e in pol]] = a
            if record == c:
                rec = dict(env=pol, seat=info[pol, 2].copy(), obs=obs, mask=mask, act=a, logp=lp, win=w)
                if other_view:
                    rec["obs2"], rec["seat2"] = venv.obs_other(pol, rng)
                    rec["np"] = info[pol, 5].copy()
        tr = live[mine & (kinds == E.DK_TRADE)]
        if len(tr):
            counts, offsets, obs, desc = venv.trade_obs(tr)
            w = ctl.win(obs)
            acc = accept_probs(partners, w, counts, offsets, obs, desc)
            ch = choose_trades(w, counts, offsets, desc, trade_cfg, rng if not greedy else None, accept=acc)
            acts[[pos[int(e)] for e in tr]] = ch
        rs = live[mine & (kinds == E.DK_RESPOND)]
        if len(rs):
            w = ctl.win(venv.respond_obs(rs))
            acts[[pos[int(e)] for e in rs]] = choose_responses(w, trade_cfg)
    return acts, rec
