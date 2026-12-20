"""A learned model of how the scripted bots answer offers.

The proposer's rule (agent.choose_trades) prices every candidate deal with the network's forecast, but
the forecast cannot say which deals the partner will sign, and a turn's one proposal is wasted if it is
refused. Against a seat the network knows to be a scripted bot (the style features of the player
tokens) the proposer can do better: this model estimates the chance that each candidate is accepted,
and the proposer offers the deal with the largest expected gain, chance of acceptance times gain.

The model is fit to offers made to the bots during play and the answers they gave, never to the bots'
code: what a person could learn by playing them often. Its inputs are what the proposer sees: both
players' position before and after the deal, the deal itself and the network's forecasts.
"""
from __future__ import annotations

import json
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

from . import engine as E

_P = E.LAYOUT["player"]
# Player features compared before and after the deal: cash, worth, liquidity, deeds, lines, utilities,
# districts, houses, hotels, income, exposure, the two risks, rank.
_COLS = np.r_[_P["cash"].start, _P["worth"], _P["deeds"], _P["districts"], _P["buildings"], _P["income"],
              _P["exposure"], _P["risk"], _P["rank"]]
_STYLE = _P["style"]
N_FEATURES = 4 * len(_COLS) + 3 + 4 + 5 + 4


def _players(obs: np.ndarray) -> np.ndarray:
    return obs[:, E.SPACE_BLOCK:E.GLOBAL_OFFSET].reshape(len(obs), E.MAXP, E.F_PLAYER)


def partner_style(obs: np.ndarray, rel: np.ndarray) -> np.ndarray:
    """Style index (0 none, 1+ a scripted bot) of relative seat rel in each observation row."""
    s = _players(obs)[np.arange(len(obs)), rel][:, _STYLE]
    return np.where(s.max(1) > 0, s.argmax(1) + 1, 0)


def deal_features(base_obs, cand_obs, desc, base_win, cand_win) -> np.ndarray:
    """One row per candidate. base_obs/base_win: the no-deal position, repeated per candidate."""
    n = len(cand_obs)
    i = np.arange(n)
    rel = desc[:, 1]
    pb, pc = _players(base_obs), _players(cand_obs)
    me_b, me_c = pb[:, 0][:, _COLS], pc[:, 0][:, _COLS]
    pa_b, pa_c = pb[i, rel][:, _COLS], pc[i, rel][:, _COLS]
    g = base_obs[:, E.GLOBAL_OFFSET:]
    return np.concatenate([
        pa_c - pa_b, me_c - me_b, pa_b, me_b,
        np.stack([desc[:, 2] / 500.0, desc[:, 3], desc[:, 4]], 1),
        np.stack([cand_win[:, 0] - base_win[:, 0], cand_win[i, rel] - base_win[i, rel], base_win[:, 0],
                  base_win[i, rel]], 1),
        g[:, 0:4], g[:, 12:13],
        pb[i, rel][:, _STYLE],
    ], 1).astype(np.float32)


class _MLP(nn.Module):
    def __init__(self, d_in: int, width: int = 128):
        super().__init__()
        self.l1 = nn.Linear(d_in, width)
        self.l2 = nn.Linear(width, width)
        self.l3 = nn.Linear(width, 1)

    def __call__(self, x):
        return self.l3(nn.relu(self.l2(nn.relu(self.l1(x)))))[:, 0]


class PartnerModel:
    def __init__(self, mean=None, std=None, width: int = 128):
        self.mean = np.zeros(N_FEATURES, np.float32) if mean is None else np.asarray(mean, np.float32)
        self.std = np.ones(N_FEATURES, np.float32) if std is None else np.asarray(std, np.float32)
        self.width = width
        self.net = _MLP(N_FEATURES, width)

    def prob(self, x: np.ndarray) -> np.ndarray:
        if not len(x):
            return np.zeros(0, np.float32)
        z = self.net(mx.array((x - self.mean) / self.std))
        return np.asarray(mx.sigmoid(z))

    def fit(self, x: np.ndarray, y: np.ndarray, epochs: int = 30, lr: float = 1e-3, batch: int = 512,
            seed: int = 0, log=print) -> dict:
        rng = np.random.default_rng(seed)
        self.mean, self.std = x.mean(0), x.std(0) + 1e-6
        idx = rng.permutation(len(x))
        nv = len(x) // 10
        va, tr = idx[:nv], idx[nv:]
        xs = mx.array((x - self.mean) / self.std)
        ys = mx.array(y.astype(np.float32))
        opt = optim.AdamW(lr, weight_decay=1e-4)

        def loss_fn(m, xb, yb):
            return nn.losses.binary_cross_entropy(m(xb), yb, with_logits=True, reduction="mean")

        step = nn.value_and_grad(self.net, loss_fn)
        best, best_w = 1e9, None
        for ep in range(epochs):
            perm = rng.permutation(tr)
            for k in range(0, len(perm), batch):
                b = mx.array(perm[k:k + batch])
                loss, grads = step(self.net, xs[b], ys[b])
                opt.update(self.net, grads)
                mx.eval(self.net.parameters(), opt.state)
            vb = mx.array(va)
            vl = float(loss_fn(self.net, xs[vb], ys[vb]))
            p = np.asarray(mx.sigmoid(self.net(xs[vb])))
            acc = float(np.mean((p > 0.5) == (y[va] > 0.5)))
            if vl < best:
                best, best_w = vl, [(k_, mx.array(v_)) for k_, v_ in tree_flatten(self.net.parameters())]
            if log and (ep % 5 == 4 or ep == epochs - 1):
                log(f"  epoch {ep + 1:3d}  validation log-loss {vl:.4f}  accuracy {acc * 100:.1f}%")
        self.net.load_weights(best_w)
        p = self.prob(x[va])
        base = float(y[tr].mean())
        ll0 = -float(np.mean(y[va] * np.log(base) + (1 - y[va]) * np.log(1 - base)))
        return dict(n_train=len(tr), n_val=nv, accept_rate=base, val_logloss=best, val_logloss_constant=ll0,
                    val_accuracy=float(np.mean((p > 0.5) == (y[va] > 0.5))))

    def save(self, path: str, meta: dict | None = None):
        self.net.save_weights(path)
        with open(path + ".json", "w") as f:
            json.dump(dict(width=self.width, mean=self.mean.tolist(), std=self.std.tolist(), **(meta or {})), f,
                      indent=1)

    @staticmethod
    def load(path: str) -> "PartnerModel":
        with open(path + ".json") as f:
            meta = json.load(f)
        m = PartnerModel(meta["mean"], meta["std"], meta["width"])
        m.net.load_weights(path)
        mx.eval(m.net.parameters())
        return m


def accept_probs(model: PartnerModel | None, win, counts, offsets, obs, desc) -> np.ndarray | None:
    """Chance each candidate is accepted, NaN where the partner is not a known scripted bot (or no model)."""
    if model is None or not counts.sum():
        return None
    rows = np.concatenate([np.arange(o + 1, o + 1 + c) for c, o in zip(counts, offsets)])
    base_rows = np.repeat(offsets, counts)
    out = np.full(len(rows), np.nan, np.float32)
    bot = partner_style(obs[base_rows], desc[:, 1]) > 0
    if bot.any():
        x = deal_features(obs[base_rows[bot]], obs[rows[bot]], desc[bot], win[base_rows[bot]], win[rows[bot]])
        out[bot] = model.prob(x)
    return out


# ------------------------------------------------------------------------------------------ data

def collect(weights: str, tables: list[list[str]], games: int, explore: float = 0.5, threads: int = 4,
            seed: int = 0, envs: int = 256, log=print, partners: PartnerModel | None = None):
    """Play the network against scripted bots and record every offer it makes to them and the answer.

    tables: bot names for the other seats of each table, e.g. [["shark", "shark"], ["shark"] * 3].
    explore: share of offers chosen at random among the deals that would gain the network something,
    so the data covers deals the usual rule would not offer.
    partners: an earlier partner model; the other offers then follow the rule that uses it.
    Returns (features, accepted, table index per row).
    """
    from .agent import TradeConfig, choose_responses, choose_trades
    from .tournament import load_controller

    ctl = load_controller(weights)
    cfg = TradeConfig()
    rng = np.random.default_rng(seed)
    v = E.VecEnv(envs, threads)
    xs, ys, ts = [], [], []
    started = done = 0
    table_of = np.zeros(envs, int)
    seat_of = np.zeros(envs, int)
    pending = {}
    t0 = time.time()

    def start(es):
        nonlocal started
        es = [int(e) for e in es]
        nps, ctrls = [], np.zeros((len(es), E.MAXP), int)
        for k, e in enumerate(es):
            t = started % len(tables)
            started += 1
            n = len(tables[t]) + 1
            seat = int(rng.integers(n))
            others = iter(tables[t])
            for s in range(n):
                ctrls[k, s] = 0 if s == seat else E.bot_ctrl(next(others))
            table_of[e], seat_of[e] = t, seat
            nps.append(n)
        v.reset(np.array(es), nps, ctrls, rng.integers(1, 2**63, len(es), dtype=np.uint64), 200, True)

    start(range(min(envs, games)))
    active = np.zeros(envs, bool)
    active[:min(envs, games)] = True
    while active.any():
        info = v.info()
        for e in list(pending):
            x, before = pending.pop(e)
            xs.append(x)
            ys.append(float(info[e, 14] > before))
            ts.append(table_of[e])
        over = np.flatnonzero(active & (info[:, 0] == E.DK_OVER))
        if len(over):
            done += len(over)
            again = over[:max(0, games - started)]
            active[over] = False
            if len(again):
                start(again)
                active[again] = True
                info = v.info()
        live = np.flatnonzero(active & (info[:, 0] != E.DK_OVER))
        if not len(live):
            continue
        acts = np.zeros(len(live), np.int32)
        pos = {int(e): k for k, e in enumerate(live)}
        kinds = info[live, 0]
        pol = live[kinds == E.DK_POLICY]
        if len(pol):
            obs, mask = v.obs(pol)
            acts[[pos[int(e)] for e in pol]] = ctl.act(obs, mask, rng, greedy=True)[0]
        tr = live[kinds == E.DK_TRADE]
        if len(tr):
            counts, offsets, obs, desc = v.trade_obs(tr)
            win = ctl.win(obs)
            choice = choose_trades(win, counts, offsets, desc, cfg,
                                   accept=accept_probs(partners, win, counts, offsets, obs, desc))
            d0 = 0
            for j, e in enumerate(tr):
                c, off = int(counts[j]), int(offsets[j])
                if c and rng.random() < explore:
                    g_me = win[off + 1:off + 1 + c, 0] - win[off, 0]
                    pool = np.flatnonzero(g_me >= cfg.me_margin)
                    if len(pool):
                        choice[j] = int(rng.choice(pool))
                if choice[j] >= 0:
                    r, k = off + 1 + choice[j], d0 + choice[j]
                    x = deal_features(obs[off:off + 1], obs[r:r + 1], desc[k:k + 1], win[off:off + 1], win[r:r + 1])
                    pending[int(e)] = (x[0], int(info[e, 14]))
                d0 += c
            acts[[pos[int(e)] for e in tr]] = choice
        rs = live[kinds == E.DK_RESPOND]
        if len(rs):
            acts[[pos[int(e)] for e in rs]] = choose_responses(ctl.win(v.respond_obs(rs)), cfg)
        v.step(live, acts)
    if log:
        log(f"collected {len(ys)} offers from {done} games in {time.time() - t0:.0f}s, "
            f"{np.mean(ys) * 100:.1f}% accepted")
    return np.array(xs, np.float32), np.array(ys, np.float32), np.array(ts)
