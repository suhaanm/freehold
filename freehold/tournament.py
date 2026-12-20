"""Matches between any players: scripted bots, networks, and networks with search.

A player spec is a string:
    bot:shark                      a scripted bot (random, eager, saver, shark)
    net:path/to/weights            the network, playing its most likely move
    search:path/to/weights?sims=64 the network inside tree search
Seats rotate across games so no player keeps the first-move advantage.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from urllib.parse import parse_qs

import numpy as np

from . import engine as E
from . import model as M
from .agent import NetController, TradeConfig, choose_responses, choose_trades
from .partner import PartnerModel, accept_probs
from .search import SearchConfig, Searcher

_NET_CACHE: dict[str, NetController] = {}


def load_controller(path: str) -> NetController:
    if path not in _NET_CACHE:
        _NET_CACHE[path] = NetController(M.load(path))
    return _NET_CACHE[path]


@dataclass
class Player:
    spec: str
    kind: str = ""
    bot: str = ""
    ctl: NetController | None = None
    searcher: Searcher | None = None
    temp: float = 0.0
    trade: TradeConfig | None = None  # this player's own deal margins (spec ?me=&partner=&accept=)
    partners: PartnerModel | None = None  # model of how scripted bots answer offers (spec ?partners=path)

    def __post_init__(self):
        kind, _, rest = self.spec.partition(":")
        self.kind = kind
        if kind == "bot":
            self.bot = rest
            return
        path, _, query = rest.partition("?")
        q = {k: v[0] for k, v in parse_qs(query).items()}
        self.ctl = load_controller(path)
        self.temp = float(q.get("temp", 0))
        if q.get("partners"):
            self.partners = PartnerModel.load(q["partners"])
        if {"me", "partner", "accept"} & q.keys():
            d = TradeConfig()
            self.trade = TradeConfig(me_margin=float(q.get("me", d.me_margin)),
                                     partner_margin=float(q.get("partner", d.partner_margin)),
                                     accept_margin=float(q.get("accept", d.accept_margin)))
        if kind == "search":
            cfg = SearchConfig(sims=int(q.get("sims", 64)), k=int(q.get("k", 8)), tau=float(q.get("tau", 0.03)),
                               c_puct=float(q.get("c", 1.5)), leaves=int(q.get("leaves", 4)), greedy=True)
            self.searcher = Searcher(self.ctl, cfg, threads=int(q.get("threads", 4)))


@dataclass
class MatchResult:
    names: list
    np: int
    games: int = 0
    wins: dict = field(default_factory=dict)
    seats: dict = field(default_factory=dict)
    rounds: list = field(default_factory=list)
    trades: list = field(default_factory=list)
    capped: int = 0
    seconds: float = 0.0
    per_game: list = field(default_factory=list)  # (lineup, winner seat[, luck per seat])
    adjusted: dict = field(default_factory=dict)  # name -> list of luck-adjusted results

    def rate(self, name: str) -> tuple[float, float]:
        n = self.seats.get(name, 0)
        p = self.wins.get(name, 0) / max(1, n)
        return p, (p * (1 - p) / max(1, n)) ** 0.5

    def rate_adjusted(self, name: str) -> tuple[float, float]:
        """Win rate with each game's dice and card luck subtracted (unbiased, lower variance)."""
        x = np.array(self.adjusted.get(name, []), np.float64)
        if len(x) < 2:
            return float("nan"), float("nan")
        return float(x.mean()), float(x.std(ddof=1) / len(x) ** 0.5)

    def summary(self) -> str:
        out = [f"{self.np}p, {self.games} games, rounds {np.mean(self.rounds):.0f}, trades/game "
               f"{np.mean(self.trades):.2f}, capped {self.capped / max(1, self.games) * 100:.1f}%, {self.seconds:.0f}s"]
        for name in dict.fromkeys(self.names):
            p, se = self.rate(name)
            line = f"  {name:48s} win {p * 100:5.1f}% ± {se * 100:.1f} over {self.seats[name]} seats"
            if self.adjusted:
                pa, sa = self.rate_adjusted(name)
                line += f" | luck-adjusted {pa * 100:5.1f}% ± {sa * 100:.1f}"
            out.append(line)
        return "\n".join(out)


def play_match(specs: list[str], games: int, threads: int = 5, round_cap: int = 200, seed: int = 0,
               trade_cfg: TradeConfig | None = None, envs: int = 256, on_step=None,
               luck: str | None = None, styles: bool = True) -> MatchResult:
    """One lineup (a spec per seat) played `games` times with the seats rotated.

    luck: weights of a network used as the forecaster for luck accounting (adds luck-adjusted rates).
    styles: tell the networks which seats are scripted bots (and which kind); off, every seat looks alike.
    """
    n = len(specs)
    trade_cfg = trade_cfg or TradeConfig()
    players = [Player(s) for s in specs]
    uniq: dict[str, int] = {}
    for p in players:
        if p.kind != "bot" and p.spec not in uniq:
            uniq[p.spec] = len(uniq)
    by_ctrl = {uniq[p.spec]: p for p in players if p.kind != "bot"}
    rng = np.random.default_rng(seed)
    envs = min(envs, games)
    v = E.VecEnv(envs, threads)
    v.show_styles(styles)
    luck_ctl = load_controller(luck) if luck else None
    if luck_ctl is not None:
        from . import luck as L
        L.enable_log(v, True)
    res = MatchResult(names=list(specs), np=n)
    started = 0
    lineup = [None] * envs

    def start(env_ids):
        nonlocal started
        ctrls, nps = [], []
        for e in env_ids:
            r = started % n
            seats = players[r:] + players[:r]
            lineup[e] = [p.spec for p in seats]
            ctrls.append([E.bot_ctrl(p.bot) if p.kind == "bot" else uniq[p.spec] for p in seats] + [0] * (E.MAXP - n))
            nps.append(n)
            started += 1
        v.reset(np.array(env_ids), nps, np.array(ctrls), rng.integers(1, 2**63, len(env_ids), dtype=np.uint64),
                round_cap, True)

    t0 = time.time()
    start(list(range(envs)))
    active = np.ones(envs, bool)
    while active.any():
        info = v.info()
        over = np.flatnonzero((info[:, 0] == E.DK_OVER) & active)
        for e in over:
            w = int(info[e, 4])
            res.games += 1
            for s, spec in enumerate(lineup[e]):
                res.seats[spec] = res.seats.get(spec, 0) + 1
                res.wins[spec] = res.wins.get(spec, 0) + int(s == w)
            res.rounds.append(int(info[e, 6]))
            res.trades.append(int(info[e, 11]))
            res.capped += int(info[e, 8])
            if luck_ctl is not None:
                gl, cl = L.take_log(v, int(e))
                lk = L.event_luck(luck_ctl, v, gl, cl, n)[0].sum(0)
                for s, spec in enumerate(lineup[e]):
                    res.adjusted.setdefault(spec, []).append(float(s == w) - float(lk[s]))
                res.per_game.append((lineup[e], w, lk[:n].tolist()))
            else:
                res.per_game.append((lineup[e], w))
        if len(over):
            again = [int(e) for e in over if started < games]
            for e in over:
                if started >= games or int(e) not in again:
                    active[e] = False
            if again:
                start(again)
                info = v.info()
        live = np.flatnonzero((info[:, 0] != E.DK_OVER) & active)
        if len(live) == 0:
            continue
        acts = decide(v, info, live, by_ctrl, rng, trade_cfg)
        if on_step is not None:
            on_step(v, info, live, acts)
        v.step(live, acts)
    res.seconds = time.time() - t0
    return res


def decide(v: E.VecEnv, info, live, by_ctrl: dict, rng, trade_cfg: TradeConfig) -> np.ndarray:
    acts = np.zeros(len(live), np.int32)
    pos = {int(e): k for k, e in enumerate(live)}
    kinds, owners = info[live, 0], info[live, 3]
    for c, p in by_ctrl.items():
        mine = owners == c
        tc = p.trade or trade_cfg
        pol = live[mine & (kinds == E.DK_POLICY)]
        if len(pol):
            if p.searcher is not None:
                games = np.stack([v.get_bytes(int(e)) for e in pol])
                out = p.searcher.run(games, rng.integers(1, 2**63, len(pol), dtype=np.uint64))
                a = out["action"]
            else:
                obs, mask = v.obs(pol)
                greedy = p.temp <= 0
                a, _, _ = p.ctl.act(obs, mask, rng, greedy=greedy, temp=max(p.temp, 1e-3))
            acts[[pos[int(e)] for e in pol]] = a
        tr = live[mine & (kinds == E.DK_TRADE)]
        if len(tr):
            counts, offsets, obs, desc = v.trade_obs(tr)
            w = p.ctl.win(obs)
            acc = accept_probs(p.partners, w, counts, offsets, obs, desc)
            acts[[pos[int(e)] for e in tr]] = choose_trades(w, counts, offsets, desc, tc, accept=acc)
        rs = live[mine & (kinds == E.DK_RESPOND)]
        if len(rs):
            w = p.ctl.win(v.respond_obs(rs))
            acts[[pos[int(e)] for e in rs]] = choose_responses(w, tc)
    return acts
