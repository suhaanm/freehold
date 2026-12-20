# The rules of Freehold

Freehold is a property-trading board game for two to four players. Players move around a 40-space
board, buy deeds, collect rent and build on whole districts. The last player who has not gone
bankrupt wins. The rules here are the ones the engine runs: every number is taken from
[`freehold/board.py`](../freehold/board.py) and [`engine/game.h`](../engine/game.h).

## The board

| Space | | Space | | Space | | Space | |
|---:|---|---:|---|---:|---|---:|---|
| 0 | **Payday** (start) | 10 | **Lockup** | 20 | **Plaza** (nothing happens) | 30 | **Arrest** (go to the Lockup) |
| 1 | Mudflat Row | 11 | Weir Street | 21 | Wick Street | 31 | Meridian Road |
| 2 | Civic card | 12 | Sluice Gate | 22 | Fortune card | 32 | Lens Terrace |
| 3 | Cockle Lane | 13 | Gasworks (utility) | 23 | Tallow Lane | 33 | Civic card |
| 4 | Heron Walk | 14 | Grist Lane | 24 | Beacon Square | 34 | Equinox Crescent |
| 5 | Bridge Toll: pay 100 | 15 | Civic card | 25 | Telegraph Office (utility) | 35 | Fortune card |
| 6 | Harbour Ferry (line) | 16 | Canal Barge (line) | 26 | Funicular (line) | 36 | Airship Mast (line) |
| 7 | Hide Street | 17 | Hemp Row | 27 | Kiln Street | 37 | Regent Spire |
| 8 | Fortune card | 18 | Cordage Court | 28 | Cullet Row | 38 | Estate Duty: pay 150 |
| 9 | Lime Yard | 19 | Rigger's Way | 29 | Crystal Arcade | 39 | Sovereign Row |

There are 28 deeds: 22 streets in eight districts, four transport lines and two utilities.

## A turn

1. **Start.** Everyone begins on Payday with 1,500. Passing or landing on Payday pays a salary of
   200. Backward moves never pay it.
2. **Roll** two dice and move. A double lets you roll again once the turn's business is done. Three
   doubles in one turn send you straight to the Lockup without moving.
3. **Land** and do what the space says:
   * an **unowned deed**: buy it at list price, or decline and it goes to **auction**. If you cannot
     afford the list price it goes to auction anyway.
   * **someone else's deed**: pay rent. A mortgaged deed pays no rent.
   * **Bridge Toll / Estate Duty**: pay 100 / 150 to the bank.
   * **Fortune / Civic**: draw the next card of that deck.
   * **Arrest**: go to the Lockup; your turn ends.
4. **Deal** (three or more players left). You may propose one trade to one other player, who accepts
   or declines.
5. **Manage.** Build, sell buildings, mortgage, or lift mortgages, then end the turn (or roll again
   after a double).

## Rent

| Deed | Rent |
|---|---|
| Street, district split between owners | base rent |
| Street, whole district held by one owner, no buildings | twice base rent |
| Street with buildings | the rent for that number of houses, or the hotel |
| Lines | 30 / 60 / 110 / 180 for an owner holding 1 / 2 / 3 / 4 lines |
| Utilities | the dice total times 5, or times 12 for an owner holding both |

Every rent follows from one rule: rent is a fixed yield on what the owner has invested in the
street (list price plus buildings at cost). The yield climbs with each building, and the third house
is the biggest jump: 7% bare, then 30%, 62%, 115%, 122% and 130% for a hotel. Later districts get a
small bonus (3.5% per district) because they are landed on slightly less often. List prices grow
linearly around the board, and the last street of each district costs 10 more.

| # | Street | District | Price | House | Rent | 1 house | 2 | 3 | 4 | Hotel | Lands / turn |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Mudflat Row | Saltmarsh | 50 | 50 | 4 | 30 | 95 | 230 | 305 | 390 | 2.42% |
| 3 | Cockle Lane | Saltmarsh | 70 | 50 | 5 | 35 | 105 | 255 | 330 | 415 | 2.56% |
| 4 | Heron Walk | Saltmarsh | 90 | 50 | 6 | 40 | 120 | 275 | 355 | 440 | 2.58% |
| 7 | Hide Street | Tannery | 110 | 50 | 8 | 50 | 135 | 310 | 390 | 485 | 2.70% |
| 9 | Lime Yard | Tannery | 140 | 50 | 10 | 60 | 155 | 345 | 430 | 525 | 2.64% |
| 11 | Weir Street | Millrace | 140 | 100 | 10 | 75 | 225 | 540 | 705 | 890 | 3.09% |
| 12 | Sluice Gate | Millrace | 150 | 100 | 11 | 80 | 230 | 555 | 720 | 905 | 2.70% |
| 14 | Grist Lane | Millrace | 180 | 100 | 13 | 90 | 250 | 590 | 755 | 945 | 2.86% |
| 17 | Hemp Row | Ropewalk | 200 | 100 | 15 | 100 | 275 | 635 | 810 | 1005 | 3.75% |
| 18 | Cordage Court | Ropewalk | 210 | 100 | 16 | 105 | 280 | 650 | 820 | 1020 | 3.30% |
| 19 | Rigger's Way | Ropewalk | 230 | 100 | 18 | 110 | 295 | 675 | 850 | 1050 | 3.39% |
| 21 | Wick Street | Lantern Quarter | 240 | 150 | 19 | 135 | 380 | 905 | 1170 | 1465 | 3.19% |
| 23 | Tallow Lane | Lantern Quarter | 260 | 150 | 21 | 140 | 395 | 930 | 1195 | 1495 | 3.14% |
| 24 | Beacon Square | Lantern Quarter | 280 | 150 | 22 | 145 | 410 | 955 | 1225 | 1525 | 3.16% |
| 27 | Kiln Street | Glassworks | 300 | 150 | 25 | 160 | 435 | 1015 | 1290 | 1605 | 3.26% |
| 28 | Cullet Row | Glassworks | 310 | 150 | 25 | 160 | 445 | 1025 | 1305 | 1620 | 3.01% |
| 29 | Crystal Arcade | Glassworks | 330 | 150 | 27 | 170 | 460 | 1055 | 1335 | 1650 | 2.94% |
| 31 | Meridian Road | Observatory Hill | 330 | 200 | 28 | 190 | 550 | 1295 | 1670 | 2090 | 3.04% |
| 32 | Lens Terrace | Observatory Hill | 340 | 200 | 29 | 195 | 555 | 1310 | 1685 | 2110 | 3.20% |
| 34 | Equinox Crescent | Observatory Hill | 370 | 200 | 31 | 205 | 580 | 1350 | 1725 | 2155 | 2.92% |
| 37 | Regent Spire | Crown Heights | 390 | 200 | 34 | 220 | 610 | 1415 | 1805 | 2250 | 2.50% |
| 39 | Sovereign Row | Crown Heights | 420 | 200 | 37 | 230 | 635 | 1460 | 1855 | 2300 | 3.00% |

Lines cost 190 and utilities 160. "Lands / turn" is the exact chance that a token ends a turn's move
on that space (the average over a player who always pays out of the Lockup and one who always stays):
see [economy.md](economy.md).

## Auctions

A deed that is declined, or that its finder cannot afford, is sold at once by **sealed-bid,
second-price auction**:

* every living player, the finder included, submits one bid without seeing the others;
* bids are on a ladder of 17 levels: no bid, then 0.1, 0.25, 0.4, 0.55, 0.7, 0.8, 0.9, 1, 1.1,
  1.2, 1.35, 1.5, 1.75, 2, 2.5 and 3 times list price, rounded to 5; you cannot bid more cash than you
  hold;
* the highest bid wins and **pays the second-highest bid** (at least the lowest rung, a tenth of the
  list price). A tie goes to the first bidder in turn order, starting with the finder;
* if nobody bids, the deed stays with the bank.

Second-price sealed bidding makes bidding what the deed is worth to you the best strategy whatever
the others do, and turns an open-ended back-and-forth into one decision per player.

## Cards

Each deck (Fortune and Civic) has 16 cards, drawn **without replacement** and reshuffled when it runs
out. The order is never secret: everyone can see which cards are still in each deck, so the next card
is a fair draw from what is left. A "leave the Lockup" pass is kept until used and stays out of the
deck meanwhile.

* **Fortune** moves you about: to Payday, Sovereign Row, Hemp Row, Weir Street or the Funicular; to
  the nearest line (pay its owner double) or the nearest utility (pay ten times the dice); back three
  or forward five; to the Lockup. It also has the pass, +100, +50, -20, "pay each player 50" and
  repairs at 25 per house and 100 per hotel.
* **Civic** is mostly money: to Payday; +200, +150, +100, +100, +50, +25, +20; "collect 10 from each
  player"; -100, -50, -50; a tax audit taking 10% of your cash; repairs at 40 per house and 115 per
  hotel; the Lockup; and the pass.

## The Lockup

Arrest, a card or a third double puts you in the Lockup. On each of your turns there you choose:

* **pay 50** and roll normally;
* **use a pass** and roll normally;
* **roll for doubles**: a double moves you out by that roll (no extra roll). After a third miss you
  pay 50 and move by the last roll.

While in the Lockup you still collect rent, trade and build. Staying in is cheap protection late in
the game, when the board is full of houses.

## Debts and bankruptcy

Rent, taxes, fines and card payments are debts. If you cannot pay in cash but could by selling
buildings and mortgaging, you must raise the money now: sell buildings back to the bank at half
their cost and mortgage deeds until the debt is covered. If even selling everything would not cover
it, you are **bankrupt**:

* your buildings go back to the bank at half cost and that cash joins your assets;
* owed to a player: that player takes all your cash, your deeds (mortgages and all) and any pass;
* owed to the bank: your deeds return to the bank unmortgaged, to be found and bought again.

The game ends when one player is left. If 200 rounds pass first, the highest **net worth** wins:
cash, plus list price for each deed (half for a mortgaged one), plus buildings at cost.

## Building

* Build only on a **whole district** you own, with **no mortgaged deed** in it.
* Build **evenly**: a street can only get its next house if no street in the district has fewer.
  Sell evenly too, from the most built street down.
* House cost is 50 on the first side of the board, 100 on the second, 150 on the third and 200 on
  the fourth. A hotel replaces four houses and costs one more house's price.
* The bank holds **32 houses and 12 hotels**. When they run out, nobody can build. Selling a hotel
  breaks it into as many houses as the bank can spare (at most four); the rest is paid out at half
  cost.
* Buildings sell back at half price.
* At most 16 management actions per turn, and no churning within a turn: you cannot build on a
  district you sold from, sell from a district you built on (unless raising a debt), or lift a
  mortgage you took this turn.

## Mortgages

A mortgage pays half the list price. Lifting it costs the loan plus 10% (55% of list price). A
mortgaged deed pays no rent, and no district with buildings on it can be mortgaged: sell the
buildings first.

## Trades

With three or more players still in, the player whose turn it is may propose one deal per turn,
after moving and before managing: any set of deeds from each side plus cash either way. Deeds can
only move if their district has no buildings. A mortgaged deed changes hands with its mortgage, and
the receiver pays 10% of the loan as a transfer fee. The partner accepts or declines; a declined
deal (the same deeds, at any price) cannot be offered to the same player again for three rounds.

With two players there are no trades: anything one player gains, the other loses, so a deal both
would accept cannot exist (see [model.md](model.md#deals)).
