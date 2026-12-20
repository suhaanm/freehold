"""The learning side: network outputs, training targets, deal choice, search and luck accounting.

These use an untrained network: every property checked here must hold whatever the weights are.
"""
from __future__ import annotations

import numpy as np
import pytest

from freehold import engine as E
from freehold import luck as L
from freehold.agent import NetController, TradeConfig, choose_responses, choose_trades
from freehold.azero import lambda_targets
from freehold.model import Net
from freehold.ppo import rotate_targets, segment_targets
from freehold.search import SearchConfig, Searcher


@pytest.fixture(scope="module")
def ctl():
    return NetController(Net())


def positions(n: int, players: int, seed: int = 0, chance: bool = False) -> list[np.ndarray]:
    """Raw states from bot games: decision states (or chance states) spread over the game."""
    rng = np.random.default_rng(seed)
    out = []
    g = E.Game(players, seed)
    while len(out) < n:
        if g.phase == E.PH["over"]:
            g = E.Game(players, int(rng.integers(1 << 30)))
        if g.is_chance:
            if chance and rng.random() < 0.3:
                out.append(g.get_bytes().copy())
            code, prob = g.outcomes()
            g.apply_outcome(int(rng.choice(code, p=prob / prob.sum())))
            continue
        if g.phase in (E.PH["trade"], E.PH["respond"]):
            g.trade_choice(-1 if g.phase == E.PH["trade"] else 0)  # propose nothing / decline
            continue
        if not chance and rng.random() < 0.3:
            out.append(g.get_bytes().copy())
        g.apply(g.bot_action("shark", int(rng.integers(1 << 30))))
    return out


# ------------------------------------------------------------------------------------------ network

def test_network_size():
    assert Net().num_params() == 388_972


@pytest.mark.parametrize("players", [2, 3, 4])
def test_forecast_is_a_distribution_over_players_still_in(ctl, players):
    games = positions(24, players, seed=players)
    obs = np.stack([E.Game.from_bytes(gb).value_obs()[0] for gb in games])
    win = ctl.win(obs)
    assert np.allclose(win.sum(1), 1, atol=1e-5)
    assert (win[:, players:] < 1e-6).all(), "empty seats get no chance of winning"


def test_sampled_actions_are_legal(ctl):
    rng = np.random.default_rng(0)
    games = positions(64, 4, seed=1)
    obs, mask = [], []
    for gb in games:
        g = E.Game.from_bytes(gb)
        obs.append(g.obs(g.decider))
        mask.append(g.legal().astype(bool))
    obs, mask = np.stack(obs), np.stack(mask)
    for greedy in (True, False):
        act, logp, win, probs = ctl.act(obs, mask, rng, greedy=greedy, return_probs=True)
        assert mask[np.arange(len(act)), act].all()
        assert np.allclose(probs.sum(1), 1, atol=1e-4)
        assert (probs[~mask] < 1e-6).all()


# ------------------------------------------------------------------------------------------ targets

def test_segment_targets_limits():
    rng = np.random.default_rng(0)
    win = rng.dirichlet(np.ones(4), size=6).astype(np.float32)
    boot = np.array([1, 0, 0, 0], np.float32)
    adv, tgt = segment_targets(win, boot, 1.0, 1.0)  # Monte Carlo: everything points at the result
    assert np.allclose(tgt, boot) and np.allclose(adv, boot[0] - win[:, 0], atol=1e-6)
    adv, tgt = segment_targets(win, boot, 0.0, 0.0)  # one-step TD
    assert np.allclose(tgt[:-1], win[1:]) and np.allclose(tgt[-1], boot)
    assert np.allclose(adv[:-1], win[1:, 0] - win[:-1, 0], atol=1e-6)


def test_lambda_targets_end_in_the_winner():
    vals = np.full((5, 4), 0.25, np.float32)
    out = np.array([0, 0, 1, 0], np.float32)
    tgt = lambda_targets(vals, out, 0.9)
    assert np.allclose(tgt[-1], out) and np.allclose(tgt.sum(1), 1)
    assert tgt[0, 2] < tgt[-1, 2] and tgt[0, 2] > 0.25  # the result fades with distance


def test_rotate_targets():
    vt = np.array([[0.5, 0.3, 0.2, 0.0], [0.1, 0.2, 0.3, 0.4]], np.float32)
    out = rotate_targets(vt, np.array([1, 3], np.int8), np.array([3, 4], np.int8))
    assert np.allclose(out[0], [0.3, 0.2, 0.5, 0.0])  # seat 1 sees itself first, then seat 2, then me
    assert np.allclose(out[1], [0.4, 0.1, 0.2, 0.3])


# ------------------------------------------------------------------------------------------ deals

def test_choose_trades_takes_the_best_deal_both_sides_want():
    cfg = TradeConfig(partner_margin=0.004)  # the strict rule of stages 1 and 2: the partner must gain too
    base = [0.30, 0.30, 0.20, 0.20]
    cands = [[0.40, 0.29, 0.16, 0.15],  # good for me, bad for partner 1: never offered
             [0.34, 0.33, 0.17, 0.16],  # both gain
             [0.36, 0.31, 0.17, 0.16],  # both gain, more for me
             [0.37, 0.30, 0.17, 0.16]]  # partner exactly even: below its margin
    win = np.array([base] + cands, np.float32)
    desc = np.zeros((4, E.DESC_DIM), np.int32)
    desc[:, 1] = 1
    details = []
    ch = choose_trades(win, np.array([4]), np.array([0]), desc, cfg, None, details)
    assert ch[0] == 2 and details[0]["choice"] == 2


def test_default_rule_offers_deals_a_little_bad_for_the_partner():
    cfg = TradeConfig()
    base = [0.30, 0.30, 0.20, 0.20]
    cands = [[0.45, 0.20, 0.18, 0.17],  # partner loses 10 points: too much, not offered
             [0.36, 0.28, 0.18, 0.18],  # partner loses 2 points: allowed, best for me
             [0.34, 0.32, 0.17, 0.17],  # both gain, but less for me
             [0.305, 0.31, 0.19, 0.195]]  # below my own margin
    win = np.array([base] + cands, np.float32)
    desc = np.zeros((4, E.DESC_DIM), np.int32)
    desc[:, 1] = 1
    assert choose_trades(win, np.array([4]), np.array([0]), desc, cfg)[0] == 1


def test_no_deal_at_a_two_player_table():
    """Under the strict rule two forecasts that sum to one cannot both rise, so nothing is offered. (The
    engine opens no trade window with two players left, so the looser default rule never meets this.)"""
    rng = np.random.default_rng(1)
    cfg = TradeConfig(partner_margin=0.004)
    p = rng.uniform(0.05, 0.95, 41)
    win = np.zeros((41, 4), np.float32)
    win[:, 0], win[:, 1] = p, 1 - p
    desc = np.zeros((40, E.DESC_DIM), np.int32)
    desc[:, 1] = 1
    assert choose_trades(win, np.array([40]), np.array([0]), desc, cfg)[0] == -1


def test_responses():
    win = np.array([[0.3, 0.7, 0, 0], [0.31, 0.69, 0, 0], [0.3, 0.7, 0, 0], [0.301, 0.699, 0, 0]], np.float32)
    assert list(choose_responses(win, TradeConfig())) == [1, 0]


# ------------------------------------------------------------------------------------------ search

def test_search_returns_legal_moves_and_a_policy(ctl):
    games = np.stack(positions(16, 4, seed=3))
    s = Searcher(ctl, SearchConfig(sims=24, k=4, greedy=True), threads=2)
    out = s.run(games, np.arange(1, 17, dtype=np.uint64))
    mask = out["root_mask"]
    assert mask[np.arange(16), out["action"]].all()
    assert np.allclose(out["pi"].sum(1), 1, atol=1e-4) and (out["pi"][~mask] == 0).all()
    assert np.allclose(out["value"].sum(1), 1, atol=1e-3)
    one = mask.sum(1) == 1
    assert (out["visits"].sum(1)[~one] > 0).all()


# ------------------------------------------------------------------------------------------ luck

def test_luck_has_zero_expectation_at_every_event(ctl):
    """Weighting each outcome's luck by its probability gives exactly zero, whatever the forecaster."""
    venv = E.VecEnv(1, 1)
    games = np.stack(positions(12, 3, seed=5, chance=True))
    checked = 0
    for i, p, v, top, codes in L._expand(ctl, venv, games, 3):
        expect = (p[:, None] * v).sum(0) / p.sum()
        total = np.zeros(4)
        for j in range(len(codes)):
            sel = top == j
            pj = p[sel].sum() / p.sum()
            got = (p[sel, None] * v[sel]).sum(0) / p[sel].sum()
            total += pj * (got - expect)
        assert np.abs(total).max() < 1e-5
        assert np.allclose(v.sum(1), 1, atol=1e-4)
        checked += 1
    assert checked >= 10


def test_event_luck_matches_realised_outcome(ctl):
    venv = E.VecEnv(1, 1)
    games = positions(8, 4, seed=7, chance=True)
    rng = np.random.default_rng(0)
    codes = []
    for gb in games:
        c, p = E.Game.from_bytes(gb).outcomes()
        codes.append(int(rng.choice(c, p=p / p.sum())))
    luck, before, after, kind = L.event_luck(ctl, venv, np.stack(games), np.array(codes, np.int32), 4)
    assert np.allclose(luck, after - before, atol=1e-6)
    assert np.allclose(before.sum(1), 1, atol=1e-4)
    assert set(kind) <= {E.PH["roll"], E.PH["jail_roll"], E.PH["card"]}


# ------------------------------------------------------------------------------------------ seat styles

def test_bot_seats_are_labelled_unless_hidden():
    sl = E.LAYOUT["player"]["style"]
    for show in (True, False):
        v = E.VecEnv(8, 1)
        v.show_styles(show)
        ctrl = np.array([[0, E.bot_ctrl("shark"), E.bot_ctrl("eager"), 0]] * 8)
        v.reset(np.arange(8), [3] * 8, ctrl, np.arange(1, 9, dtype=np.uint64), 200, True)
        info = v.info()
        pol = np.flatnonzero(info[:, 0] == E.DK_POLICY)
        obs, _ = v.obs(pol)
        pl = obs[:, E.SPACE_BLOCK:E.GLOBAL_OFFSET].reshape(len(pol), E.MAXP, E.F_PLAYER)
        style = pl[:, :, sl]
        assert (style[:, 0] == 0).all()  # the network's own seat is never labelled
        if show:
            # the two bots, at relative seats 1 and 2, carry their own one-hot: eager 2nd, shark 4th
            assert (style[:, 1:3].sum(-1) == 1).all()
            assert sorted(style[0, 1:3].argmax(-1).tolist()) == [1, 3]
        else:
            assert (style == 0).all()


# ------------------------------------------------------------------------------------------ partner model

def test_bot_partners_are_scored_by_expected_gain():
    cfg = TradeConfig()
    base = [0.30, 0.30, 0.20, 0.20]
    cands = [[0.45, 0.20, 0.18, 0.17],  # +15 for me, -10 for the bot: allowed, the bot decides for itself
             [0.36, 0.28, 0.18, 0.18],  # +6 for me
             [0.305, 0.31, 0.19, 0.195]]  # below my own margin even if sure to be accepted
    win = np.array([base] + cands, np.float32)
    desc = np.zeros((3, E.DESC_DIM), np.int32)
    desc[:, 1] = 1
    one = lambda acc: choose_trades(win, np.array([3]), np.array([0]), desc, cfg,
                                    accept=np.array(acc, np.float32))[0]
    assert one([0.9, 0.9, 1.0]) == 0           # 13.5 expected beats 5.4
    assert one([0.2, 0.9, 1.0]) == 1           # 3 expected loses to 5.4
    assert one([np.nan, np.nan, np.nan]) == 1  # not a known bot: the usual rule, 15 is not on offer


def test_partner_model_learns_how_the_bots_answer():
    from freehold.partner import N_FEATURES, PartnerModel, collect
    x, y, t = collect("weights/freehold.safetensors", [["shark", "shark"], ["eager"] * 3], 24, threads=1,
                      envs=24, log=None)
    assert x.shape == (len(y), N_FEATURES) and set(np.unique(y)) <= {0.0, 1.0}
    assert 0 < y.mean() < 1 and set(np.unique(t)) == {0, 1}
    m = PartnerModel()
    r = m.fit(x, y, epochs=3, log=None)
    p = m.prob(x)
    assert r["n_train"] + r["n_val"] == len(y) and ((p >= 0) & (p <= 1)).all()


def test_accept_probs_only_for_bot_partners():
    from freehold.partner import PartnerModel, accept_probs
    v = E.VecEnv(16, 1)
    ctrl = np.array([[0, E.bot_ctrl("shark"), 0, 0]] * 16)  # seat 2 is a network: no label
    v.reset(np.arange(16), [3] * 16, ctrl, np.arange(1, 17, dtype=np.uint64), 200, True)
    rng = np.random.default_rng(0)
    for _ in range(4000):  # play on (random legal moves, no deals) until some seat 0 has deals to offer
        info = v.info()
        tr = np.flatnonzero((info[:, 0] == E.DK_TRADE) & (info[:, 2] == 0))
        if len(tr):
            counts, offsets, obs, desc = v.trade_obs(tr)
            if counts.sum() and len(set(desc[:, 0])) == 2:
                break
        live = np.flatnonzero(info[:, 0] != E.DK_OVER)
        acts = np.zeros(len(live), np.int32)
        pol = live[info[live, 0] == E.DK_POLICY]
        if len(pol):
            _, mask = v.obs(pol)
            k = np.isin(live, pol)
            acts[k] = [rng.choice(np.flatnonzero(m)) for m in mask]
        rs = info[live, 0] == E.DK_RESPOND
        acts[rs] = 0
        acts[info[live, 0] == E.DK_TRADE] = -1
        v.step(live, acts)
    else:
        pytest.skip("no table reached a deal with both partners on offer")
    win = np.full((len(obs), E.MAXP), 0.25, np.float32)
    p = accept_probs(PartnerModel(), win, counts, offsets, obs, desc)
    assert np.isnan(p[desc[:, 0] == 2]).all() and not np.isnan(p[desc[:, 0] == 1]).any()
