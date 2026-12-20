# Designing the economy

Freehold's prices and rents are not typed in by hand. They follow from a few constants in
[`freehold/board.py`](../freehold/board.py), checked against an exact model of where tokens land.
Run `.venv/bin/python scripts/design_economy.py` to print every number on this page.

![economy](../media/economy.png)

## Where tokens land

[`freehold/markov.py`](../freehold/markov.py) models one token as a Markov chain over rolls. A
state is "on space p, having rolled d doubles so far this turn" or "in the Lockup, attempt k". Each
roll of two dice moves to a new state: three doubles go to the Lockup, Arrest sends you there, and a
card space branches on the 16 cards of its deck. The stationary distribution, divided by the rate at
which turns start, gives how often a token ends a move on each space per turn.

The two Lockup strategies bracket every real player:

| | always pay out | always stay in |
|---|---:|---|
| rolls per turn | 1.187 | 1.166 |
| most landed | Lockup 7.3%, Funicular 4.0%, Hemp Row 4.0%, Payday 3.8% | Lockup 6.8%, Funicular 3.7%, Payday 3.5%, Hemp Row 3.5% |
| least landed | the Fortune spaces, about 1% each (most Fortune cards move you away) | the same |

A token leaving the Lockup throws 2 to 12, so the spaces 6 to 9 past it (Hemp Row, Cordage Court,
Rigger's Way, and the Canal Barge just before them) are the busiest streets on the board. Cards
that send you to a named space (Payday, Hemp Row, Weir Street, the Funicular, Sovereign Row, the
nearest line or utility) add to those.

## Prices and rents

* **Price** grows linearly around the board: `40 + 9.5 × position`, rounded to 10, plus 10 for the
  last street of each district.
* **House cost** steps up once per side: 50, 100, 150, 200.
* **Rent is a yield** on what the owner has invested (price plus buildings at cost):

  | buildings | none | 1 | 2 | 3 | 4 | hotel |
  |---|---:|---:|---:|---:|---:|---:|
  | yield per landing | 7% | 30% | 62% | 115% | 122% | 130% |

  plus 3.5% per district along the board, since later districts are landed on a little less. A whole
  district with no buildings pays double the bare rent.

The yield curve is the design. The third house has the steepest step, so the best marginal
investment on any district is getting every street to three houses; the fourth house and the hotel
are worth having but no longer pay for themselves as quickly. A bare district earns almost nothing,
so owning one is an option on building, not an income.

## Payback

Expected rent per opponent turn on a district is the sum over its streets of landing rate times
rent. Divided into the investment it gives the payback time:

| district | streets | landed per turn | whole district | 3 houses each | hotels | cost at 3 houses |
|---|---:|---:|---:|---:|---:|---:|
| Saltmarsh | 3 | 7.6% | 277 | 34 | 31 | 660 |
| Tannery | 2 | 5.3% | 260 | 32 | 28 | 550 |
| Millrace | 3 | 8.6% | 241 | 28 | 25 | 1,370 |
| Ropewalk | 3 | 10.4% | 188 | 23 | 20 | 1,540 |
| Lantern Quarter | 3 | 9.5% | 199 | 24 | 21 | 2,130 |
| Glassworks | 3 | 9.2% | 199 | 24 | 21 | 2,290 |
| Observatory Hill | 3 | 9.2% | 194 | 24 | 21 | 2,840 |
| Crown Heights | 2 | 5.5% | 207 | 25 | 22 | 2,010 |

Payback is in opponent turns; against three opponents divide by three to get rounds. Two things fall
out of it:

* **Every district pays back in a similar time once built**, 20 to 34 opponent turns at three
  houses. No district is a trap and none is a free win: the cheap ones are slower but affordable
  early, the dear ones faster but need two or three thousand of investment.
* **Ropewalk is the best district on the board**, because of where it sits relative to the Lockup:
  it has the shortest payback at every level.

Lines pay back in 33 opponent turns with all four, 100 with two; utilities in 59 with both. They are
steady income and good trading stock, not a strategy.

## Why sealed second-price auctions

Every declined deed is auctioned, so auctions are frequent. An open auction is a long sequence of
tiny decisions, and its outcome depends on bidding order and bluffing. A sealed second-price auction
is one decision per player, and bidding what the deed is really worth to you is the best strategy
whatever the others do. The network only has to learn what a deed is worth to it, in a given
position, which is exactly what its value head already estimates.

## Why the card order is public

Each deck is drawn without replacement, so cards already drawn change the odds of the next one.
Making the remaining cards public keeps the game one of perfect information apart from the dice and
the shuffle, so a position can be forecast without guessing at hidden state, and the luck of each
draw can be measured exactly.
