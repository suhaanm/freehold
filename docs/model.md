# How the Freehold player works

This page covers the engine interface, the network, how deals are priced, the two training stages,
the tree search and the luck accounting. Results are in the [README](../README.md).

## The engine

The rules live in a C++ engine ([`engine/game.h`](../engine/game.h)) exposed to Python through a
small C API. Python never sees an individual game step: it hands the engine a batch of games, the
engine runs every game forward until each one needs an outside decision, and Python answers all of
them in one batched forward pass of the network. Scripted bots are decided inside the engine, so
bot seats cost nothing on the Python side.

A game is a state machine whose states come in three kinds:

* **chance**: dice to roll or a card to draw. The engine can list the exact outcomes and their
  probabilities (15 dice outcomes, doubles counted apart; a card is a uniform draw from what is left
  in the deck);
* **decision**: a player must choose. Routine choices (Lockup, buy, bid, raise cash, build, sell,
  mortgage, lift a mortgage, end the turn) are one of 123 policy actions; trade proposals and
  responses are separate;
* **over**: someone won.

Everything between those states is deterministic. That split is what makes the exact luck
accounting and the chance nodes in search cheap: both just ask the engine for the outcomes of a
chance state.

## What the network sees

The observation is written from the point of view of the player deciding ("me"). Players are listed
by seat relative to me: 0 is me, 1 plays next, and so on, so the same network plays any seat at any
table size. It has three parts:

| Part | Features | Examples |
|---|---:|---|
| 40 spaces | 38 each | owner (relative), mortgage, buildings, rent now and with one more building, how much of its district each player holds, chance each player lands here next turn, expected income, distance from each token, what the current decision is about, which of the four space actions are legal, whether buying it completes a district for me or for someone else |
| 4 players | 35 each | present, alive, seat, cash, net worth, position, Lockup state and passes, deeds and districts held, buildings, income, exposure to rent, risk of having to raise cash or of going bankrupt, turn order, debt, rank, and whether the seat is a known scripted bot (which of the four) |
| the game | 36 | table size, players left, which decision this is, round and rounds left, houses and hotels left in the bank, doubles rolled, last roll, the deed under auction and the bids so far, debts in progress, management steps used, which cards are left in each deck, total cash in play |

The last four player features were added for stage 3: they say which seats are scripted bots, the
way a person at the table would know they are playing the shark bot. Seats played by a network, or by
a person, carry zeros there, and so do bots when the labels are switched off
(`VecEnv.show_styles(False)`, `evaluate.py bots --hide`). Networks from stages 1 and 2 were saved
before these features existed; they load with zero weights on them and play exactly as before.

The fixed facts of each space (kind, district, price, house cost, rent table, long-run landing rate)
are not in the observation: the network keeps them in a frozen table that is joined to each space's
features.

## The network

![network](../media/network.svg)

A transformer over 45 tokens: one game token, four player tokens and forty space tokens. Width 96,
4 heads, 4 blocks, 388,972 parameters. Seats that are empty at a two- or three-player table are
masked out of attention.

Each attention head has a learned bias for every pair of tokens. The board never changes shape, so
that bias can hold its wiring: which spaces a token can reach in one roll, which spaces form a
district, which space a card can send you to.

Every output is read off the token it is about:

* **space head**: four logits on each space token: build, sell (22 streets), mortgage, lift mortgage
  (28 deeds), 100 actions in all;
* **global head**: from the game token and the mean of the space tokens: end turn, the three Lockup
  choices, buy, decline, and the 17 bid levels, 23 actions;
* **value head**: one logit per player token (joined with the game token). A softmax over the players
  still alive gives each one's **chance of winning**.

Illegal actions are masked before the softmax. The value head is the forecast used everywhere else:
it is the critic in training, it prices every trade, it is the leaf evaluation in search, and it
measures luck.

## Deals

Trades are where this genre gets interesting and where hand-written strategies are weakest. There
are far too many possible trades to put in the action space, so the engine generates candidates and
the value head picks among them.

**Candidates** ([`engine/trades.h`](../engine/trades.h)). Almost every trade worth making is about
districts: it completes one for somebody, or moves a deed toward that. The generator builds three
kinds of deal from district structure: swaps that complete a district for both sides, the deeds that
complete a district for one side in exchange for cash, and a single deed that leaves its receiver one
deed short of a district. Each is priced at a grid of cash amounts, up to 48 candidates per window.
Deeds in a district with buildings cannot move, and a deal the partner turned down recently is not
offered again.

**Choosing** ([`freehold/agent.py`](../freehold/agent.py)). For every candidate the engine writes out
the position as it would be after the deal, and one batched forward pass forecasts every player's
chance of winning in each. The proposer offers the deal that raises its own chance the most (by at
least 1 point), among those its forecast says cost the partner at most 5 points. The partner then
runs its own forward pass and accepts if the deal raises its own chance of winning by at least 0.2
points. The margins keep players from trading on noise.

In stages 1 and 2 the proposer instead required the partner to gain too (by 0.4 points): the deals a
sensible partner would sign. That rule is safe but leaves money on the table. The shark bot prices
deals with a heuristic, and it signs deals the forecast rates as bad for it; letting the proposer
offer those raised the win rate against sharks by about 4 points at three players and 5 at four.
Against copies of the network it changes nothing measurable (32.4% at a three-player table and
24.8% at four, against even shares of 33.3% and 25%, 1,500 games each): the network simply declines
deals that are bad for it. Stage 3 trains with the new rule, and the final player uses it.

**Offering to a bot** ([`freehold/partner.py`](../freehold/partner.py)). A turn allows one proposal, and
a refused one is a wasted turn. Against two sharks the network offers eight or nine deals a game and the
sharks sign about a fifth of them, and the network's forecast could not tell the ones they would sign
from the ones they would refuse: both had the same forecast gains on average. A person who played the
shark often would learn what it signs. The partner model does that: a small classifier (two hidden
layers of 128) that estimates the chance a scripted bot accepts a given deal. Its 72 inputs are what the
proposer sees: both players' cash, worth, deeds, districts, buildings, income and risks before and after
the deal, the deal itself, the forecasts, the table size and which bot the partner is. It was fit to
29,464 offers the stage 2 network made to the bots in 3,000 games, half of them picked at random among
the deals that would gain it something, so that the data covers deals the usual rule would not offer,
and to the answers the bots gave. It never reads the bots' code. The bots turn out to be very
predictable: on held-out offers it is right 99.3% of the time (log-loss 0.020, against 0.509 for a
constant guess of the 20% acceptance rate), and it stays calibrated on the offers the new rule makes: of
the offers it gave at least an 80% chance, 98% were signed.

When the partner is a known scripted bot, the proposer offers the deal with the largest expected
gain, the chance of acceptance times its own forecast gain (at least 1 point if signed), with no
limit on what the deal costs the bot: the bot decides for itself. Against a network, or a bot the
player is not told about, the rule above applies unchanged. With the stage 2 network this alone
raised the win rate against sharks from 72.7% to 77.9% at three players and from 51.7% to 57.9% at
four (4,000 games each); with the final network it turns 1.7 signed deals a game into 2.6 (35% of
offers signed, against 19%).
Stage 3 trains with the partner model in the loop.

Deals need three or more players left; the engine opens no trade window with two, where one player's
gain is always the other's loss. With three or four, two players can both gain at the expense of
those not in the room. The network makes about five deals in a four-player game.

## Stage 1: PPO self-play

![pipeline](../media/pipeline.svg)

[`freehold/ppo.py`](../freehold/ppo.py). 768 games run at once. Each new game draws a table size
(2, 3 or 4 players, with probabilities 0.2, 0.3, 0.5) and an opposition:

* 60%: the current network in every seat;
* 25%: past snapshots of the network in the other seats (a pool of the last 16, sampled toward the
  most recent);
* 15%: scripted bots (shark 50%, eager 30%, saver 10%, random 10%).

**Reward and critic.** The only reward is winning. The critic is the network's own forecast: for
each decision, the advantage is GAE (λ 0.95) over the forecast for the deciding player, and the
forecast for every seat is trained toward λ-returns that end in a one-hot vector of who won. Games
last several hundred decisions, much longer than one update, so trajectories are cut at each update
and bootstrapped from the forecast at the cut.

**Forecast from every seat.** A win forecast should not depend on who is looking at the board, but
nothing forces that: from its own seat the network was a few points more optimistic early in a game
than the other players were about it. Search mixes forecasts made from different seats, so that
inconsistency shows up as noise. The fix is a second value loss: each training position is also
encoded as a randomly chosen other player sees it, and that player's forecast is trained toward the
same target with the seats rotated.

**Settings.** 32,768 decisions per update, 2 epochs, minibatch 2,048, Adam with learning rate
3e-4 decaying to 3e-5, clip 0.2, entropy bonus 0.01 decaying to 0.002, value weight 0.5. During
training a proposer sometimes (5%) offers a random deal the partner would accept, so the value head
sees the consequences of deals it would not choose.

## Search

![search](../media/search.svg)

[`engine/search.h`](../engine/search.h). Gumbel tree search with chance nodes, for any number of
players:

* **root**: sample k = 8 candidate moves with Gumbel noise on the network's prior, then split the
  simulation budget among them by sequential halving until one is left;
* **decision nodes** below the root choose by PUCT on the deciding player's own chance of winning;
* **chance nodes** pick the outcome whose share of visits lags its probability most, so visits follow
  the exact odds instead of a sampled roll;
* **leaves** ask the network for its forecast: one probability per player. Values are backed up as
  vectors, so each player is judged by its own share (max^n).

Trades are not searched: inside the tree the trade window passes without a deal. Hundreds of trees
run at once and Python evaluates the leaves of all of them in one batch.

The search also returns an **improved policy**: softmax(log prior + Q / τ) over the legal moves,
with unvisited moves valued at the network's own forecast. That is the training target of stage 2.

## Stage 2: search-guided self-play

[`freehold/azero.py`](../freehold/azero.py). Starting from the stage-1 network, every routine
decision of every network seat is made by search (48 simulations, Gumbel noise at the root so play
keeps exploring); 20% of tables include scripted bots. Each decision leaves a training example:

* **policy target**: the improved policy from search;
* **value target**: a λ-return (λ 0.9) over the search's root values for every seat, ending in the
  winner. Search values are less noisy than raw outcomes and better than raw forecasts.

The network is trained toward both with cross-entropy, from both seats' points of view, out of a
replay buffer of the most recent ~200k decisions, and the updated network goes straight back into
search. Trades are still priced by the value head, so a sharper value head also makes better deals.

## Stage 3: against the bots

[`freehold/ppo.py`](../freehold/ppo.py) again, from the stage-2 network, with three changes: the
network is told which seats are scripted bots (the style features above), it proposes to them through
the partner model, and most of its games are against them. 70% of tables are the network against
bots (shark 75%, eager 15%, saver 5%, random 5%), 20% against itself and 10% against its recent
snapshots; tables have two, three or four players with probabilities 0.1, 0.55, 0.35. The learning
rate falls from 1e-4 to 2e-5 and there is no entropy bonus: this is fine-tuning of a policy that is
already good, and the benchmark plays its most likely move.

The kept run is the last of five. Two earlier ones, from before the partner model, trained without
the seat labels and then with them; neither moved the benchmark in about a hundred updates (on the
tuning games, 74% at three players before and after). A short probe trained only against sharks, to
see how far specializing could go, gained about two points (within the noise of the 2,000 games it
was measured on) before it was stopped. The fourth run already had the partner model in the loop but
kept stage 1's entropy bonus: it gained about two points at three players and lost three at four.
The fifth, described above, gained at three players and held at four; its checkpoints levelled off
against the shark after about 100 updates and it was stopped after 200 (0.9 hours).

On the evaluation games (8,000 per table) it wins 79.9% at three players against two sharks and 58.0%
at four against three, where the stage-2 network with the same deal rule and partner model wins 78.5%
and 57.6%. Head to head with the stage-2 network, luck-adjusted, it is level at two players (51.9%)
and a little weaker at three and four (30.4% against an even share of 33.3%, 23.8% against 25%): it
gave up a little strength against networks for its gain against the bots. Averaged over table sizes
that is 0.7 points below an even share, within the one point that the rule fixed before the
comparison allows ([`scripts/reproduce.sh`](../scripts/reproduce.sh)), so stage 3 is the final
network.

## After stage 3: one more push

Stage 3 ended a tenth of a point short of the goal of more than 80% at three players against two sharks,
so about two more hours went into it. Everything was tried on the tuning games, where the stage-3
network wins 80.5% and 80.4% of 4,000 three-player games against two sharks on two seeds:

* **Deal margins.** Accepting only deals the forecast says are worth at least 1 or 3 points (instead of
  0.2), or offering only ones worth at least 0 or 2 points (instead of 1): 79.7% to 80.6%.
* **Finer prices.** Offering each deal at nine prices instead of five, so the partner model can find the
  cheapest one a shark still signs: 80.1%.
* **Weight averaging.** The mean of stage 3's checkpoints from update 100 to 200: 81.1% and 79.7% on the
  two seeds.
* **Stage 4.** One more hour of PPO from the stage-3 network: three-player tables 70% of the time (two
  and four players 5% and 25%), sharks 85% of the bots (eager 10%, saver 5%), self-play and snapshots
  30% as before, the learning rate from 5e-5 down to 1e-5 and no entropy bonus. Its checkpoints, scored
  every 40 updates, rose from 79.4% at update 40 to 81.7% and 81.8% at the end (update 202).

The first three are within the noise of those games (about ±1.2 points). For stage 4 a rule was written
down before any of its checkpoints was scored ([`scripts/reproduce.sh`](../scripts/reproduce.sh), step
`stage4`): the checkpoint with the best total over the two tuning seeds, which was the last, replaces
stage 3 only if, on the evaluation games, it wins more three-player games against two sharks than stage
3 (8,000 games), at least 57% of four-player games against three, and head to head with stage 3 it is no
more than one point below an even share, luck-adjusted and averaged over table sizes.

On the evaluation games it won 81.8% at three players (95% interval 81.0–82.6%), against stage 3's
79.9%, and 58.4% at four (57.4–59.5%), so the first two conditions hold. Head to head with stage 3,
luck-adjusted, it wins 44.6% at two players, 32.9% at three and 25.3% at four (even shares 50%, 33.3%
and 25%), 1.8 points below an even share on average: the hour spent on three-player tables against bots
cost it heads-up play. The third condition fails, so stage 3 stays the final network, and stage 4 is
included as [`weights/stage4.safetensors`](../weights/stage4.safetensors) for anyone who wants the
stronger player against the bots.

## Luck accounting

![luck](../media/luck.svg)

[`freehold/luck.py`](../freehold/luck.py). Dice and cards decide a lot in this genre, which makes
comparing two players expensive: a few hundred games leave a wide margin of error. Luck accounting
removes much of that noise without biasing the result.

At every chance event in a game, the engine expands all outcomes down to the next decision (up to
four chance events deep, through forced moves). The network forecasts each position, and

    luck = forecast after the outcome that happened - probability-weighted forecast over all outcomes

for every player. Whatever the forecaster, the expected luck of every event is exactly zero, so

    adjusted score = (1 if won else 0) - total luck over the game

has the same expectation as the plain win rate, with much less variance. The forecaster only
decides how much variance goes away: the better it is, the more. This is the same idea as variance
reduction in backgammon rollouts and in poker "all-in EV" accounting.

The forecast at a decision point uses the network's value head as the decider sees it; at a chance
point it is the exact expectation over outcomes; at the end of the game it is the result.

## Scripted bots

[`engine/bots.h`](../engine/bots.h) holds the benchmark ladder:

* **random**: a uniformly random legal action;
* **eager**: buys everything, builds whenever it can, accepts any trade that looks good for itself;
* **saver**: keeps a large cash cushion, never trades;
* **shark**: values completion and blocking, keeps a cash reserve sized to the largest bill it could
  face next move, builds toward three houses on its best district first, sits in the Lockup late in
  the game, and trades completion deals priced by a heuristic net worth.

The shark is the strongest of them and the main benchmark, though not by a wide margin: head to head
it is level with eager (50%), and at four players it wins 38% against three eagers where an even share
is 25%. It is also the hardest of them for the network to beat. Pairwise results, 2,000 games each:
[results/ladder.json](../results/ladder.json).
