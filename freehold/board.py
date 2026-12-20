"""The Freehold board: layout, economy and card decks.

This file is the single source of truth for the game's content. `scripts/gen_tables.py` turns it into
`engine/tables.h`, and `tests/test_engine.py` checks that the compiled engine reports the same numbers.

The economy is not a list of hand-typed prices. Prices grow linearly along the board, building costs
step up once per side, and every rent is a yield on what the owner has invested in that property, so
the whole rent table follows from a handful of constants. `scripts/design_economy.py` checks the result
against an exact Markov chain of where tokens land.
"""
from __future__ import annotations

from dataclasses import dataclass

N_SPACES = 40
START_CASH = 1500
SALARY = 200
JAIL_POS = 10
GO_TO_JAIL_POS = 30
JAIL_FINE = 50
BANK_HOUSES = 32
BANK_HOTELS = 12
MORTGAGE_RATE = 0.5  # a mortgage pays out half the list price
UNMORTGAGE_RATE = 0.55  # lifting it costs the loan plus 10% interest
TRANSFER_INTEREST = 0.05  # taking over a mortgaged deed in a trade costs 10% of the loan (5% of price)

KINDS = ["street", "line", "utility", "start", "jail", "free", "go_to_jail", "tax", "fortune", "civic"]
K_STREET, K_LINE, K_UTIL, K_START, K_JAIL, K_FREE, K_GOTOJAIL, K_TAX, K_FORTUNE, K_CIVIC = range(10)


@dataclass(frozen=True)
class Group:
    name: str
    color: str
    house_cost: int


GROUPS = [
    Group("Saltmarsh", "#7c8fa6", 50),
    Group("Tannery", "#b0643a", 50),
    Group("Millrace", "#3fa7a0", 100),
    Group("Ropewalk", "#d99a2b", 100),
    Group("Lantern Quarter", "#c8463d", 150),
    Group("Glassworks", "#6aa84f", 150),
    Group("Observatory Hill", "#3c6fb5", 200),
    Group("Crown Heights", "#7a4ea3", 200),
]
N_GROUPS = len(GROUPS)
G_LINE, G_UTIL = 8, 9  # group ids used for lines and utilities

# Rent is a yield on the owner's investment (price + buildings). Index = buildings (5 = hotel).
# The third house carries the largest jump in yield, so it has the best marginal return.
RENT_YIELD = [0.07, 0.30, 0.62, 1.15, 1.22, 1.30]
GROUP_YIELD_BONUS = 0.035  # later districts are landed on less often, so they pay slightly more per dollar
LINE_RENT = [0, 30, 60, 110, 180]  # by number of lines the owner holds
UTIL_MULT = [0, 5, 12]  # dice total times this, by number of utilities held
LINE_PRICE = 190
UTIL_PRICE = 160


def _round5(x: float) -> int:
    return int(5 * round(x / 5))


def street_price(pos: int) -> int:
    """List price grows linearly with the position on the board, rounded to 10."""
    return int(10 * round((40 + 9.5 * pos) / 10))


@dataclass(frozen=True)
class Space:
    pos: int
    kind: int
    name: str
    group: int = -1
    price: int = 0
    house_cost: int = 0
    rents: tuple[int, ...] = ()
    tax: int = 0


def _street(pos: int, name: str, group: int, last: bool) -> Space:
    g = GROUPS[group]
    price = street_price(pos) + (10 if last else 0)
    bonus = 1 + GROUP_YIELD_BONUS * group
    base = max(4, round(RENT_YIELD[0] * price * bonus))
    rents = [base] + [_round5(RENT_YIELD[k] * (price + k * g.house_cost) * bonus) for k in range(1, 6)]
    return Space(pos, K_STREET, name, group, price, g.house_cost, tuple(rents))


# The layout. Districts: Saltmarsh 3, Tannery 2, then four districts of 3, Observatory Hill 3,
# Crown Heights 2. Lines sit six spaces into each side; utilities at 13 and 25.
_LAYOUT = [
    (0, K_START, "Payday"),
    (1, K_STREET, "Mudflat Row", 0),
    (2, K_CIVIC, "Civic"),
    (3, K_STREET, "Cockle Lane", 0),
    (4, K_STREET, "Heron Walk", 0),
    (5, K_TAX, "Bridge Toll", 100),
    (6, K_LINE, "Harbour Ferry"),
    (7, K_STREET, "Hide Street", 1),
    (8, K_FORTUNE, "Fortune"),
    (9, K_STREET, "Lime Yard", 1),
    (10, K_JAIL, "Lockup"),
    (11, K_STREET, "Weir Street", 2),
    (12, K_STREET, "Sluice Gate", 2),
    (13, K_UTIL, "Gasworks"),
    (14, K_STREET, "Grist Lane", 2),
    (15, K_CIVIC, "Civic"),
    (16, K_LINE, "Canal Barge"),
    (17, K_STREET, "Hemp Row", 3),
    (18, K_STREET, "Cordage Court", 3),
    (19, K_STREET, "Rigger's Way", 3),
    (20, K_FREE, "Plaza"),
    (21, K_STREET, "Wick Street", 4),
    (22, K_FORTUNE, "Fortune"),
    (23, K_STREET, "Tallow Lane", 4),
    (24, K_STREET, "Beacon Square", 4),
    (25, K_UTIL, "Telegraph Office"),
    (26, K_LINE, "Funicular"),
    (27, K_STREET, "Kiln Street", 5),
    (28, K_STREET, "Cullet Row", 5),
    (29, K_STREET, "Crystal Arcade", 5),
    (30, K_GOTOJAIL, "Arrest"),
    (31, K_STREET, "Meridian Road", 6),
    (32, K_STREET, "Lens Terrace", 6),
    (33, K_CIVIC, "Civic"),
    (34, K_STREET, "Equinox Crescent", 6),
    (35, K_FORTUNE, "Fortune"),
    (36, K_LINE, "Airship Mast"),
    (37, K_STREET, "Regent Spire", 7),
    (38, K_TAX, "Estate Duty", 150),
    (39, K_STREET, "Sovereign Row", 7),
]


def _build() -> list[Space]:
    spaces = []
    group_members: dict[int, list[int]] = {}
    for row in _LAYOUT:
        if row[1] == K_STREET:
            group_members.setdefault(row[3], []).append(row[0])
    for row in _LAYOUT:
        pos, kind, name = row[0], row[1], row[2]
        if kind == K_STREET:
            g = row[3]
            spaces.append(_street(pos, name, g, last=pos == group_members[g][-1]))
        elif kind == K_LINE:
            spaces.append(Space(pos, K_LINE, name, G_LINE, LINE_PRICE))
        elif kind == K_UTIL:
            spaces.append(Space(pos, K_UTIL, name, G_UTIL, UTIL_PRICE))
        elif kind == K_TAX:
            spaces.append(Space(pos, K_TAX, name, tax=row[3]))
        else:
            spaces.append(Space(pos, kind, name))
    assert [s.pos for s in spaces] == list(range(N_SPACES))
    return spaces


SPACES = _build()
PROPERTIES = [s.pos for s in SPACES if s.kind in (K_STREET, K_LINE, K_UTIL)]  # 28 deeds
STREETS = [s.pos for s in SPACES if s.kind == K_STREET]  # 22 buildable
GROUP_MEMBERS = {g: [s.pos for s in SPACES if s.group == g] for g in range(N_GROUPS + 2)}
LINES = GROUP_MEMBERS[G_LINE]
UTILS = GROUP_MEMBERS[G_UTIL]
assert len(PROPERTIES) == 28 and len(STREETS) == 22 and len(LINES) == 4 and len(UTILS) == 2

# ---------------------------------------------------------------------------------------------
# Cards. Each deck is 16 cards drawn without replacement and reshuffled when empty. The order is
# never hidden information: every player knows which cards are still in the deck, so the next card
# is a fair draw from the rest. A release pass leaves the deck while a player holds it.

C_MOVE_TO, C_MOVE_BY, C_NEAREST_LINE, C_NEAREST_UTIL, C_JAIL, C_RELEASE = 0, 1, 2, 3, 4, 5
C_CASH, C_EACH, C_REPAIRS, C_CASH_PCT = 6, 7, 8, 9
CARD_KINDS = ["move_to", "move_by", "nearest_line", "nearest_util", "jail", "release", "cash", "each_player",
              "repairs", "cash_pct"]


@dataclass(frozen=True)
class Card:
    kind: int
    a: int = 0
    b: int = 0
    text: str = ""


FORTUNE = [
    Card(C_MOVE_TO, 0, 0, "The tide turns. Advance to Payday."),
    Card(C_MOVE_TO, 39, 0, "A suitor in Crown Heights. Advance to Sovereign Row."),
    Card(C_MOVE_TO, 17, 0, "Hired at the ropeworks. Advance to Hemp Row."),
    Card(C_MOVE_TO, 11, 0, "Inspect the mill. Advance to Weir Street."),
    Card(C_MOVE_TO, 26, 0, "Take the Funicular up the hill."),
    Card(C_NEAREST_LINE, 2, 0, "Catch the next ride: advance to the nearest line and pay its owner double."),
    Card(C_NEAREST_UTIL, 10, 0, "Meter reading: advance to the nearest utility and pay its owner ten times the dice."),
    Card(C_MOVE_BY, -3, 0, "You forgot your umbrella. Go back three spaces."),
    Card(C_MOVE_BY, 5, 0, "A tailwind. Move forward five spaces."),
    Card(C_JAIL, 0, 0, "Caught smuggling lace. Go to the Lockup."),
    Card(C_RELEASE, 0, 0, "A friend at the courthouse. Keep this pass to leave the Lockup."),
    Card(C_CASH, 100, 0, "Your harbour bond matures. Collect 100."),
    Card(C_CASH, 50, 0, "A lucky wager. Collect 50."),
    Card(C_CASH, -20, 0, "Fined for loitering on the quay. Pay 20."),
    Card(C_EACH, -50, 0, "Elected harbour master. Pay each player 50."),
    Card(C_REPAIRS, 25, 100, "Storm damage. Pay 25 per house and 100 per hotel."),
]

CIVIC = [
    Card(C_MOVE_TO, 0, 0, "Advance to Payday."),
    Card(C_CASH, 200, 0, "A distant aunt leaves you her savings. Collect 200."),
    Card(C_CASH, 150, 0, "Your patent is licensed. Collect 150."),
    Card(C_CASH, 100, 0, "Pension fund dividend. Collect 100."),
    Card(C_CASH, 100, 0, "You win the regatta. Collect 100."),
    Card(C_CASH, 50, 0, "Refund from the guild. Collect 50."),
    Card(C_CASH, 25, 0, "Sold your old fishing boat. Collect 25."),
    Card(C_CASH, 20, 0, "Found coins in the plaza fountain. Collect 20."),
    Card(C_EACH, 10, 0, "Street festival. Collect 10 from each player."),
    Card(C_CASH, -100, 0, "Your roof leaks. Pay 100."),
    Card(C_CASH, -50, 0, "Apprentice fees. Pay 50."),
    Card(C_CASH, -50, 0, "Doctor's visit. Pay 50."),
    Card(C_CASH_PCT, -10, 0, "Tax audit. Pay 10% of your cash."),
    Card(C_REPAIRS, 40, 115, "Building inspection. Pay 40 per house and 115 per hotel."),
    Card(C_JAIL, 0, 0, "Mistaken identity. Go to the Lockup."),
    Card(C_RELEASE, 0, 0, "Bail paid by the guild. Keep this pass to leave the Lockup."),
]
DECKS = [FORTUNE, CIVIC]
assert all(len(d) == 16 for d in DECKS)


def net_worth_parts(price: int, houses: int, house_cost: int, mortgaged: bool) -> int:
    """Value of one deed for the net-worth tiebreak: list price (half if mortgaged) plus buildings at cost."""
    return (price // 2 if mortgaged else price) + houses * house_cost
