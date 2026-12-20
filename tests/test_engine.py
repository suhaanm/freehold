"""Rules engine: invariants under random play, and targeted rule checks."""
from __future__ import annotations

import numpy as np
import pytest

from freehold import board as B
from freehold import engine as E

T = E.tables()


def test_tables_match_board():
    for s in B.SPACES:
        assert T["kind"][s.pos] == s.kind
        assert T["group"][s.pos] == s.group
        assert T["price"][s.pos] == s.price
        assert T["house_cost"][s.pos] == s.house_cost
        assert T["tax"][s.pos] == s.tax
        if s.rents:
            assert tuple(T["rents"][s.pos]) == s.rents
    assert abs(T["stat_land"].sum() - 1.187) < 0.05  # landings per turn (rolls per turn incl. doubles)


def test_bid_ladder_increasing():
    for p in B.PROPERTIES:
        amts = [E.bid_amount(p, k) for k in range(E.N_BID)]
        assert amts[0] == 0 and all(b > a for a, b in zip(amts, amts[1:]))
        assert abs(amts[8] - B.SPACES[p].price) <= 5  # level 8 is list price


def check_invariants(g: E.Game):
    s = E.parse_snapshot(g.snapshot())
    houses = s["houses"]
    hotels = int((houses == 5).sum())
    small = int(houses[houses < 5].sum())
    assert s["bank_hotels"] + hotels == B.BANK_HOTELS
    assert s["bank_houses"] + small == B.BANK_HOUSES
    for g_id in range(B.N_GROUPS):
        mem = B.GROUP_MEMBERS[g_id]
        h = houses[mem]
        if h.sum() > 0:
            owners = set(s["owner"][mem])
            assert len(owners) == 1 and -1 not in owners, "buildings need the whole district"
            assert not s["mortgaged"][mem].any(), "no mortgages under buildings"
    for x in range(B.N_SPACES):
        if x not in B.PROPERTIES:
            assert s["owner"][x] == -1 and houses[x] == 0
        if s["owner"][x] == -1:
            assert not s["mortgaged"][x] and houses[x] == 0
        elif not s["alive"][s["owner"][x]]:
            raise AssertionError("dead players own nothing")
    for p in range(s["np"]):
        if s["alive"][p]:
            assert s["cash"][p] >= 0 or (s["phase"] == "raise" and s["debtor"] == p)
    return s


def random_game(np_players: int, seed: int, trade_p: float = 0.5, max_steps: int = 20000):
    rng = np.random.default_rng(seed)
    g = E.Game(np_players, seed, round_cap=120, trades=True)
    steps = 0
    while g.phase != E.PH["over"] and steps < max_steps:
        steps += 1
        if g.is_chance:
            code, prob = g.outcomes()
            assert abs(prob.sum() - 1) < 1e-9 and len(code) > 0
            g.apply_outcome(int(rng.choice(code, p=prob)))
            continue
        check_invariants(g)
        if g.kind == E.DK_TRADE:
            c = g.trades()
            g.trade_choice(int(rng.integers(len(c))) if len(c) and rng.random() < trade_p else -1)
            continue
        if g.kind == E.DK_RESPOND:
            g.trade_choice(int(rng.random() < 0.5))
            continue
        m = g.legal()
        assert m.any()
        legal = np.flatnonzero(m)
        if g.phase == E.PH["manage"] and rng.random() < 0.5:
            a = E.A_END
        else:
            a = int(rng.choice(legal))
        g.apply(a)
    assert g.phase == E.PH["over"], "random games end by the round cap at the latest"
    return g


@pytest.mark.parametrize("np_players", [2, 3, 4])
def test_random_play_invariants(np_players):
    for seed in range(6):
        g = random_game(np_players, seed)
        assert 0 <= g.winner < np_players


ROLL_SUM = [2, 3, 4, 4, 5, 6, 6, 7, 8, 8, 9, 10, 10, 11, 12]
ROLL_DBL = [1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]


def roll(total: int, double: bool = False) -> int:
    return next(k for k in range(15) if ROLL_SUM[k] == total and ROLL_DBL[k] == int(double))


def prop(pos: int) -> int:
    return B.PROPERTIES.index(pos)


def street(pos: int) -> int:
    return B.STREETS.index(pos)


def position(n: int = 2, cur: int = 0, phase: str = "roll") -> E.Game:
    """A quiet game: no trades, seat `cur` to act."""
    g = E.Game(n, 0, trades=False)
    g.set("cur", 0, cur)
    g.set("phase", 0, E.PH[phase])
    return g


def own(g: E.Game, seat: int, *spaces: int, houses: int = 0):
    for x in spaces:
        g.set("owner", x, seat)
        g.set("houses", x, houses)


def test_rent_rules():
    g = position(3)
    own(g, 1, 17)
    assert g.rent(17) == 15                       # base rent
    own(g, 1, 18, 19)
    assert g.rent(17) == 30                       # a whole district doubles unimproved rent
    g.set("houses", 17, 3)
    assert g.rent(17) == 635
    g.set("mortgaged", 18, 1)
    assert g.rent(18) == 0                        # mortgaged deeds collect nothing
    for k, x in enumerate(B.LINES):
        own(g, 2, x)
        assert g.rent(6) == B.LINE_RENT[k + 1]
    assert g.rent(6, mode=1) == 2 * B.LINE_RENT[4]  # "nearest line" card pays double
    own(g, 1, 13)
    assert g.rent(13, dice=8) == 8 * 5
    own(g, 1, 25)
    assert g.rent(13, dice=8) == 8 * 12
    assert g.rent(13, dice=8, mode=2) == 80       # "nearest utility" card pays ten times the dice


def test_landing_pays_rent_and_salary():
    g = position(2)
    own(g, 1, 1, 3, 4, houses=2)
    g.set("bank_houses", 0, B.BANK_HOUSES - 6)
    g.set("pos", 0, 35)
    g.set("cash", 0, 1000)
    g.apply_outcome(roll(6))                      # 35 -> 1, past Payday
    assert g.get("pos", 0) == 1
    assert g.get("cash", 0) == 1000 + B.SALARY - 95
    assert g.get("cash", 1) == B.START_CASH + 95
    assert g.phase == E.PH["manage"] and g.decider == 0


def test_declined_deed_goes_to_second_price_auction():
    for bids, winner, price in [((0, 10, 9), 1, E.bid_amount(9, 9)),   # pays the second bid
                                ((0, 9, 9), 1, E.bid_amount(9, 9)),    # a tie goes to the first in turn order
                                ((0, 5, 0), 1, E.bid_amount(9, 1)),    # a lone bid pays the reserve
                                ((0, 0, 0), -1, 0)]:                   # nobody bids: the deed stays unsold
        g = position(3)
        g.apply_outcome(roll(9))                  # 0 -> 9, Lime Yard (140)
        assert g.phase == E.PH["buy"]
        g.apply(E.A_DECLINE)
        assert g.phase == E.PH["auction"]
        for seat, level in enumerate(bids):
            assert g.decider == seat
            g.apply(E.A_BID + level)
        assert g.get("owner", 9) == winner
        if winner >= 0:
            assert g.get("cash", winner) == B.START_CASH - price
        assert g.phase == E.PH["manage"]          # trades are off in these positions


def test_short_of_cash_goes_straight_to_auction():
    g = position(3)
    g.set("cash", 0, 100)
    g.apply_outcome(roll(9))
    assert g.phase == E.PH["auction"]
    m = g.legal()
    assert m[E.A_BID] and not m[E.A_BID + 8]      # cannot bid more than it holds


def test_raise_cash_by_mortgage():
    g = position(2)
    own(g, 0, 37)
    g.set("cash", 0, 50)
    g.set("pos", 0, 32)
    g.apply_outcome(roll(6))                      # 32 -> 38, Estate Duty 150
    assert g.phase == E.PH["raise"] and g.decider == 0
    assert np.flatnonzero(g.legal()).tolist() == [E.A_MORT + prop(37)]
    g.apply(E.A_MORT + prop(37))
    assert g.get("mortgaged", 37) == 1
    assert g.get("cash", 0) == 50 + 195 - 150
    assert g.phase == E.PH["manage"]


def test_bankrupt_to_player_hands_over_everything():
    g = position(2)
    own(g, 0, 1)
    own(g, 1, 37, 39, houses=5)
    g.set("bank_hotels", 0, B.BANK_HOTELS - 2)
    g.set("cash", 0, 10)
    g.set("pos", 0, 31)
    g.apply_outcome(roll(6))                      # 31 -> 37, a hotel
    assert g.phase == E.PH["over"] and g.winner == 1
    assert g.get("owner", 1) == 1                 # the deed went to the creditor
    assert g.get("cash", 1) == B.START_CASH + 10


def test_bankrupt_to_bank_returns_deeds():
    g = position(3)
    own(g, 0, 1)
    g.set("mortgaged", 1, 1)
    g.set("cash", 0, 10)
    g.set("pos", 0, 32)
    g.apply_outcome(roll(6))                      # Estate Duty, cannot pay
    assert g.get("alive", 0) == 0
    assert g.get("owner", 1) == -1 and g.get("mortgaged", 1) == 0
    assert g.phase != E.PH["over"] and g.decider == 1


def test_even_building_and_no_mortgage_under_houses():
    g = position(2, phase="manage")
    own(g, 0, 17, 18, 19)
    g.set("cash", 0, 2000)
    m = g.legal()
    assert all(m[E.A_BUILD + street(x)] for x in (17, 18, 19))
    g.apply(E.A_BUILD + street(17))
    m = g.legal()
    assert not m[E.A_BUILD + street(17)] and m[E.A_BUILD + street(18)] and m[E.A_BUILD + street(19)]
    assert not m[E.A_SELL + street(17)]          # no selling back what was built this turn
    assert not any(m[E.A_MORT + prop(x)] for x in (17, 18, 19))
    assert g.get("bank_houses") == B.BANK_HOUSES - 1


def test_hotel_breaks_into_what_the_bank_has():
    g = position(2, phase="manage")
    own(g, 0, 37, 39, houses=5)
    g.set("bank_hotels", 0, B.BANK_HOTELS - 2)
    g.set("bank_houses", 0, 2)
    cash = g.get("cash", 0)
    g.apply(E.A_SELL + street(37))
    assert g.get("houses", 37) == 2 and g.get("bank_houses") == 0
    assert g.get("bank_hotels") == B.BANK_HOTELS - 1
    assert g.get("cash", 0) == cash + 3 * 200 // 2


def test_lockup():
    g = position(2, phase="jail")
    g.set("in_jail", 0, 1)
    g.set("pos", 0, 10)
    m = g.legal()
    assert m[E.A_ROLL_JAIL] and m[E.A_PAY_JAIL] and not m[E.A_PASS_JAIL]
    g.apply(E.A_ROLL_JAIL)
    assert g.phase == E.PH["jail_roll"]
    g.apply_outcome(roll(7))                      # no double: stays
    assert g.get("in_jail", 0) == 1 and g.get("jail_turns", 0) == 1 and g.get("pos", 0) == 10
    g.set("jail_turns", 0, 2)
    g.set("phase", 0, E.PH["jail_roll"])
    g.apply_outcome(roll(7))                      # third miss: pay the fine and move
    assert g.get("in_jail", 0) == 0 and g.get("pos", 0) == 17
    assert g.get("cash", 0) == B.START_CASH - B.JAIL_FINE
    assert g.phase == E.PH["buy"]
    g2 = position(2, phase="jail_roll")
    g2.set("in_jail", 0, 1)
    g2.set("pos", 0, 10)
    g2.apply_outcome(roll(8, True))               # a double frees, but gives no extra roll
    assert g2.get("in_jail", 0) == 0 and g2.get("pos", 0) == 18 and g2.get("reroll") == 0


def test_third_double_goes_to_lockup():
    g = position(3)
    g.set("doubles", 0, 2)
    g.apply_outcome(roll(4, True))
    assert g.get("pos", 0) == 10 and g.get("in_jail", 0) == 1
    assert g.decider == 1 and g.phase == E.PH["roll"]


def test_cards_are_drawn_without_replacement():
    g = position(2)
    g.apply_outcome(roll(8))                      # 0 -> 8, Fortune
    assert g.phase == E.PH["card"]
    code, prob = g.outcomes()
    assert len(code) == 16 and np.allclose(prob, 1 / 16)
    state = g.get_bytes()
    for c in code:
        h = E.Game.from_bytes(state)
        h.apply_outcome(int(c))
        h.set("phase", 0, E.PH["card"])
        c2, p2 = h.outcomes()
        assert len(c2) == 15 and c not in c2 and np.allclose(p2, 1 / 15)


def test_chance_distributions():
    g = E.Game(4, 3)
    while not g.is_chance:
        g.apply(int(np.flatnonzero(g.legal())[0]))
    code, prob = g.outcomes()
    assert len(code) == 15 and abs(prob.sum() - 1) < 1e-12
    sums = {}
    for c, p in zip(code, prob):
        sums[c] = p
    assert abs(max(prob) - 6 / 36) < 1e-12


def test_vecenv_matches_bots_only_games_finish():
    v = E.VecEnv(64, 2)
    ctrl = np.array([[E.bot_ctrl("shark")] * 4] * 64)
    v.reset(np.arange(64), [4] * 64, ctrl, np.arange(1, 65, dtype=np.uint64), 200, True)
    info = v.info()
    assert (info[:, 0] == E.DK_OVER).all() and (info[:, 12] == 0).all()
    assert set(info[:, 4]) <= {0, 1, 2, 3}


def test_external_seat_protocol():
    """An external seat sees only its own decisions; trades and responses come through their kinds."""
    v = E.VecEnv(16, 2)
    ctrl = np.array([[0, E.bot_ctrl("shark"), E.bot_ctrl("eager"), 0]] * 16)
    v.reset(np.arange(16), [4] * 16, ctrl, np.arange(1, 17, dtype=np.uint64), 150, True)
    rng = np.random.default_rng(0)
    for _ in range(20000):
        info = v.info()
        live = np.flatnonzero(info[:, 0] != E.DK_OVER)
        if len(live) == 0:
            break
        assert (info[live, 3] == 0).all(), "only external seats surface"
        acts = np.zeros(len(live), np.int32)
        pol = live[info[live, 0] == E.DK_POLICY]
        if len(pol):
            _, m = v.obs(pol)
            for j, i in enumerate(pol):
                acts[np.searchsorted(live, i)] = rng.choice(np.flatnonzero(m[j]))
        tr = live[info[live, 0] == E.DK_TRADE]
        if len(tr):
            counts, offsets, obs, desc = v.trade_obs(tr)
            assert obs.shape[0] == (counts + 1).sum() and desc.shape[0] == counts.sum()
            assert (counts > 0).all()
            for j, i in enumerate(tr):
                acts[np.searchsorted(live, i)] = rng.integers(-1, counts[j])
        rs = live[info[live, 0] == E.DK_RESPOND]
        if len(rs):
            o = v.respond_obs(rs)
            assert o.shape == (2 * len(rs), E.OBS_DIM)
            for i in rs:
                acts[np.searchsorted(live, i)] = rng.integers(0, 2)
        v.step(live, acts)
    info = v.info()
    assert (info[:, 0] == E.DK_OVER).all() and (info[:, 12] == 0).all()
