# Freehold

**A property-trading board game, and a neural network that learned to play it from scratch.**

Freehold is an original game in the property-trading genre: two to four players move around a 40-space
board, buy deeds, bid in auctions, build on whole districts, trade with each other and try to bankrupt
everyone else. This repository holds the game as a fast C++ engine, a 389k-parameter transformer that
plays every seat at every table size, the pipeline that trained it in about seven hours on a laptop,
and the tools used to measure it.

![a four-player game between copies of the network](media/freehold.gif)

*Four copies of the network playing each other. On the right: each player's cash, net worth and deeds,
the network's forecast of everyone's chance of winning, and how lucky each player has been with the
dice and cards so far. [Full game (MP4)](media/selfplay.mp4).*

**At a glance**

* Against two copies of the shark bot, the strongest scripted player, it wins **79.9%** of three-player
  games (an even share is 33%); against three, **58.0%** of four-player games (25%); head to head, 90%.
* One more hour of training aimed at three-player tables (stage 4) wins **81.8%** of them against two
  sharks, but gives up heads-up strength, so by a rule fixed in advance it ships as a second network
  rather than the default.
* The largest single gain came from outside the network: a small model, learned from offers made to the
  bots, of which deals they will sign. It turns wasted proposals into deals: +5 points at three players
  and +6 at four.
* Against two sharks it wins 98.7% of the games in which the dice treat it at least evenly; nearly all
  of its losses are games where its luck ran well below zero.
* Tree search on top of the network adds nothing measurable, and neither did a stage of search-guided
  self-play.
* Luck accounting removes two thirds of the variance of a four-player result, so comparing two players
  takes about three times fewer games.

## Contents

* [The game](#the-game)
* [Quick start](#quick-start)
* [How it works](#how-it-works): engine, network, deals, training, search, luck accounting
* [Results](#results): strength, one more push, each change, the partner model, losses, training, search,
  forecast, luck
* [What it learned](#what-it-learned)
* [Repository layout](#repository-layout)
* [Reproducing everything](#reproducing-everything)

## The game

![the board](media/board.png)

The board has 22 streets in eight districts, four transport lines and two utilities. Everyone starts with
1,500 and collects 200 each time they pass Payday. Land on an unowned deed and you can buy it; decline
and it is sold in a **sealed-bid, second-price auction** in which every player bids once. Own a whole
district and you can build houses and hotels on it, evenly. Rent, taxes and fines become debts: raise
the cash by selling and mortgaging, or go bankrupt. With three or more players left, the player whose turn
it is may **propose one deal** (deeds and cash either way) to any other player. The last player standing
wins; at 200 rounds the richest does.

Everything is original: the board, names, prices, rent tables and cards. The economy is designed rather
than typed in: prices grow linearly around the board, rent is a fixed yield on what the owner has
invested (with the biggest step at the third house), and an exact Markov chain of where tokens land
checks that every district pays back in a similar time. Which cards are left in each deck is public, so
nothing is hidden: only the dice and the next card are left to chance. Full rules:
[docs/rules.md](docs/rules.md); economy: [docs/economy.md](docs/economy.md).

![landing rates and paybacks](media/economy.png)

## Quick start

Requires macOS on Apple silicon (the network runs on [MLX](https://github.com/ml-explore/mlx)), Python
3.10+, a C++17 compiler and, for videos, ffmpeg.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

```bash
bash engine/build.sh
```

```bash
.venv/bin/python -m pytest -q
```

Play against the trained network in the terminal (`--hints` shows the network's forecast and the move it
would make in your place; `--board board.png` keeps a picture of the board up to date):

```bash
.venv/bin/python scripts/play.py --players 4 --hints
```

Watch it play: record and render a game to MP4.

```bash
.venv/bin/python scripts/make_video.py --weights weights/freehold.safetensors --out game.mp4
```

Benchmark it against the scripted bots:

```bash
.venv/bin/python scripts/evaluate.py bots --weights weights/freehold.safetensors --games 400
```

## How it works

Details in [docs/model.md](docs/model.md).

### The engine

The rules are a C++ state machine ([engine/game.h](engine/game.h)). Every state is a **chance** event
(dice, a card), a **decision** (one of 123 routine actions, or a trade) or the end of the game; everything
in between is deterministic. Python hands the engine a batch of hundreds of games, the engine runs each
one until it needs an outside decision, and the network answers all of them in one batched forward pass.
Scripted bots decide inside the engine. Because chance is an explicit state with exact outcome
probabilities, tree search and luck accounting can branch on every roll and card exactly instead of
sampling.

![a turn](media/turn.svg)

### The network

![network](media/network.svg)

A transformer over 45 tokens, one per space, one per player and one for the game, written from the point
of view of the player deciding. Each attention head has a learned bias for every pair of tokens, so the
fixed wiring of the board (which spaces a roll can reach, which form a district) can be learned directly.
Every output is read off the token it is about: build, sell and mortgage logits on the space tokens; end
turn, Lockup choices, buy and the 17 bid levels on the game token; and **one value per player token**,
softmaxed over the players still in: each player's chance of winning.

### Deals priced by the forecast

Trades are where this genre is most interesting and where hand-written strategies are weakest, and they
are not in the action space. The engine generates up to 48 candidate deals from district structure
(swaps that complete a district for both sides, the deeds that complete one side's district for cash, a
deed that leaves its receiver one short), and writes out the position after each. One batched forward
pass forecasts everyone's chance of winning in every one of them. The proposer offers the deal that raises
its own chance the most, among those its forecast says cost the partner at most 5 points; the partner
accepts if its own forecast goes up.

Deals need three or more players: with two, one player's gain is the other's loss. With three or four,
two players can both gain at the expense of everyone not in the room. An earlier version of the rule
offered only deals the forecast says help the partner too; dropping that requirement costs nothing
against copies of the network, which decline bad deals, and gains about 4 points against the shark bot,
which signs them.

**A model of the partner.** A turn allows one proposal, and the sharks signed only about one in five of
the network's offers; its forecast could not tell which ones they would sign. So, like a person who has
played the bots often, the player learns what they accept: a small classifier
([freehold/partner.py](freehold/partner.py)) fit to about 29,000 offers made to the bots in play and
the answers they gave (never to the bots' code). It is right 99% of the time on held-out offers. When
the partner is a known bot, the proposer offers the deal with the largest expected gain, chance of
acceptance times its own forecast gain; signed deals per game against two sharks go from 1.7 to 2.6.

### Training

![pipeline](media/pipeline.svg)

**Stage 1: PPO self-play** (4.5 hours). 768 games at a time at random table sizes, against the current
network (60%), its past snapshots (25%) or scripted bots (15%). The only reward is winning. The critic is
the network's own forecast: advantages are GAE over the deciding player's forecast, and the forecasts for
every seat are trained toward λ-returns ending in who actually won. Each position is also encoded as a
random other player sees it and trained toward the same outcome, so the forecast does not depend on who
is looking.

**Stage 2: search-guided self-play** (1.75 hours). Every routine move of every network seat is chosen by
tree search; the policy is trained toward the search's improved policy and the forecast toward λ-returns
over the search's root values.

**Stage 3: against the bots** (0.9 hours). PPO again, from the stage 2 network, now told which
seats are scripted bots (four new inputs on each player token) and proposing to them through the partner
model. Most games are against the bots (shark 75%, eager 15%, saver 5%, random 5%) at three and four
players, the rest against itself and its snapshots. No entropy bonus and a gentle learning rate: this is
fine-tuning of a policy that is already good. It is the fifth try at this stage; the earlier four, and
what this one gave up for its gain, are in [docs/model.md](docs/model.md#stage-3-against-the-bots).

**Stage 4: one more push** (1 hour). The same again from the stage 3 network, with three-player tables
70% of the time, sharks 85% of the bots and half the learning rate. It is stronger against the bots and
weaker heads-up, and is kept as a second network ([results](#one-more-push)).

### Search

![search](media/search.svg)

Gumbel tree search for any number of players ([engine/search.h](engine/search.h)): sequential halving
over a few sampled moves at the root, PUCT on the deciding player's own chance of winning below it,
chance nodes whose visits follow the exact dice and card odds, and a vector of win chances backed up so
every player is judged by its own share.

### Luck accounting

![luck](media/luck.svg)

At every roll and card the engine expands every outcome to the next decision and the network forecasts
each one. A player's luck at that event is the forecast after what happened minus the probability-weighted
forecast over everything that could have. Its expectation is exactly zero whatever the forecaster, so
subtracting a player's total luck from its result gives an **unbiased** score with much of the dice noise
removed: two thirds of the variance at four players ([numbers](#luck)).

## Results

All numbers come from evaluation games on a seed that was never used while tuning anything, with 95%
intervals. The scripted bots ([docs/model.md](docs/model.md#scripted-bots)) are the benchmark: the
**shark** values deeds by what they do for districts, bids hard and trades hard; **eager** buys and
builds everything it can; **saver** keeps a cash cushion; **random** plays random legal moves. The
shark is the strongest of them, though not by a wide margin.

### Against the bots

![strength against the bots](media/strength.png)

Against two sharks at three players the final network wins **79.9%** of 8,000 games (95% interval
79.0–80.8%; an even share is 33%), and against three sharks at four players **58.0%** (57.0–59.1%; an
even share is 25%). Head to head it beats the shark 90% of the time, and at a table of three eager bots
it wins 91%. The goal set for this run was more than 80% at three players: it ends a tenth of a point
short, with 80% inside the interval. Stage 4 ([below](#one-more-push)) gets past it, at a cost.

Not told which seats are bots, the same network wins 73.2% and 51.2% (8,000 games each): knowing who
it is playing is worth about seven points at both table sizes, through the partner model and what
stage 3 learned about the bots. Stages 1 and 2, as they played when they were trained, won 68–69% and
47%. The bars above are 1,000 games per table.

### One more push

Stage 3 ended a tenth of a point short of the goal, so it got one more hour of training aimed at three-
player tables against sharks (stage 4), under a rule written down before any of its checkpoints was
scored ([docs/model.md](docs/model.md#after-stage-3-one-more-push)). On the same evaluation games stage
4 wins **81.8%** at three players against two sharks (95% interval 81.0–82.6%) and 58.4% at four against
three. But head to head with stage 3 it wins only 44.6% at two players, luck-adjusted, and the rule
required it to stay within a point of an even share averaged over table sizes; it ends 1.8 points below.
So stage 3 stays the default network, and stage 4 is included as
[`weights/stage4.safetensors`](weights/stage4.safetensors): the stronger player against the bots, the
weaker one heads-up (`--weights weights/stage4.safetensors` in any of the scripts). Three cheaper ideas
did nothing measurable on the tuning games: different deal margins, finer prices on offers to the bots,
and averaging stage 3's last checkpoints.

### One change at a time

![each change against the shark](media/steps.png)

Each point is 4,000 games against sharks only, on the same game seeds. Stage 2 added nothing
measurable to stage 1 (69.4% against 68.9% at three players). Letting the network offer deals that are a
little bad for the partner added 3 points at three players and 5 at four; the partner model added
another 5 and 6; stage 3 added 1.5 at three players and nothing at four. Told nothing about who the bots
are, the final network falls back to where the deal rule left stage 2: the partner model has no bot to
model, and what stage 3 learned about the bots goes unused.

### The partner model

![the partner model](media/partner.png)

Three players against two sharks, 2,000 games for each rule. With the usual rule the final network
offers about nine deals a game and the sharks sign 19% of them, 1.7 a game. The model's estimate for
each of those offers is right 99.0% of the time: the offers it gives a low chance are refused, the ones
it gives a high chance are signed, and very few fall in between. Offering by expected gain instead, the
network makes fewer offers (7.5 a game) and gets more of them signed: 2.6 a game, 35%. The model was fit
to offers made by the stage-2 network; on the final network's it is about as accurate (99.0%, against
99.3% on held-out offers when it was fit).

### What decides the games it loses

![luck in wins and losses](media/luck_split.png)

Every game here also went through luck accounting (below): how much the dice and cards moved the
network's chance of winning, summed over the game. In the 62% of three-player games in which its luck
came out at zero or better, it won 98.7%; in the rest it won 45%. 92% of its losses were games in which
luck took more than 20 points off its chance of winning. At four players the split is 93% and 18%.
Against these opponents it rarely loses a game the dice leave even, so the way up from here is playing
better from behind. The same 1,000 three-player games, luck-adjusted, give 80.3% ± 1.6, in line with the
79.9% of the 8,000-game headline.

### Training

![training](media/training.png)

Checkpoints from all three stages, 400 games a point. Every checkpoint here plays with the final deal
rule and partner model, so the curves show what the network learned rather than when its deal rule
changed. Against the sharks (top left), stage 1 does nearly all of its work in the first ten minutes:
by update 40 it wins 73% at three players. After that the three-player rate wanders between 70% and
80% for four hours with no trend, while the two-player rate climbs from 81% to 89% and the four-player
rate from about 50% to the mid and high 50s.

Against a fixed opponent, the network at the end of stage 1 (top right), the two-player curve keeps
climbing for four hours, from about 25% to an even share: the network went on improving at heads-up
play long after the bots stopped showing it. At four players the earlier checkpoints are only a few
points below an even share after the first half hour. Stage 2 leaves the two-player curve flat and
lifts the four-player one to 29–31%, a few points above an even share; stage 3 ends where stage 2 did
against stage 1, and its gain against the sharks is real but small: 1.4 points at three players over
8,000 games.

The bottom row is the running average of the training games themselves. In stage 3 (dashed) most
four-player games include bots, so those stretches are not comparable with the rest.

### Search adds nothing measurable

![search](media/search_strength.png)

The final network with tree search against the same network without it, luck-adjusted: 400 two-player
games and 200 four-player games (one searching seat against three plain ones) at each budget. With 16
simulations per move search wins 49.9% ± 4.0 head to head and 24.2% ± 3.4 at four players; with 64,
49.8% ± 4.2 and 24.5% ± 3.6. Even shares are 50% and 25%. Within a few points, search on top of this
network gains nothing, and the stage of search-guided training gained nothing measurable against the
bots either. A plausible reason, not tested here: much of a player's fate is in the dice, the
network's forecast already prices the decisions well, and a few dozen simulations spread over chance
nodes cannot see far enough past the next roll to correct it.

### The forecast

![calibration](media/calibration.png)

500 games of the final network against itself at each table size, every forecast at every decision.
When it gives a player a chance of x, that player wins about x of the time: within 2 points in every
bin at two and three players. At four players it is a little too cautious about leaders, who win 3 to 5
points more often than forecast when it gives them 40–80%. Its Brier score is 0.112, 0.132 and 0.107
at two, three and four players, against 0.250, 0.222 and 0.188 for an even share to everyone, and the
forecast for a player is nearly the same whichever seat it is computed from (about 2 points apart on
average). Stage 3 cost the two-player forecast something: the stage-2 network scores 0.097 on its own
two-player games. Stage 3 played few of those, and mostly against bots.

### Luck

![luck](media/luck.png)

500 games of the final network against itself at two and four players, with its own forecast as the
forecaster. At four players luck accounting removes 66% of the variance of a result, so measuring a
win rate to the same precision takes about three times fewer games, and on average the dice handed the
winner about half a win (+0.48). At two players it removes only 23%, which goes with the weaker
two-player forecast: the stage-2 network, on its own games, removes 56% at two players and 68% at four
(the green bars). Either way the adjusted score is unbiased; a better forecaster only removes more
noise.

## What it learned

![how the network plays](media/behavior.png)

From 500 games between four copies of the final network:

* **It lets one district go to auction.** It buys nearly every deed it lands on, except on Observatory
  Hill (330–370), which it declines nine times in ten, and Glassworks, one time in five. A declined deed
  goes at once to a sealed second-price auction in which everyone bids, the decliner included, and the
  network bids about 0.82 times list price for Observatory Hill. Crown Heights, dearer still, it buys 96%
  of the time: two deeds make that district, three make Observatory Hill.
* **It pays over list for the districts it wants.** In auctions its average bid for Tannery, Millrace and
  Ropewalk is 1.1 to 1.3 times list price; for the dear districts, the lines and the utilities it bids
  below list. Ropewalk has the shortest payback on the board, and Tannery and Millrace are the cheapest
  to build up after Saltmarsh ([docs/economy.md](docs/economy.md#payback)).
* **It builds wide before tall.** Of every building it buys, 32% are first houses, 27% second, 21%
  third, 13% fourth and 8% hotels.
* **It stays in the Lockup late.** In the first ten rounds it pays, or uses a pass, to leave at once 93%
  of the time; from round 20 on, about one time in ten. In the Lockup a player still collects rent, and
  late in the game the board is expensive to walk.
* **It raises cash by mortgaging.** Over the 500 games it mortgaged 17,171 deeds and paid off 14,760, but
  sold buildings back only 721 times.

![deals](media/trades.png)

Copies of the network sign 5.6% of each other's offers, 3.8 deals per four-player game. Every candidate
deal is a point on the left: the proposer's forecast gain against the partner's. Most lie along a
diagonal, where one side's gain is the other's loss; the deals that are offered sit just right of zero
for the proposer and at most 5 points below zero for the partner, and a copy signs only those that
raise its own forecast. A quarter of signed deals complete a district for the proposer and a third for
the partner, who pays cash for it; 15% complete one for each side.

![one game](media/game.png)

The game in the video, as the network forecast it. Rose was down to about 5% by round 16 and won on
three of Sky's landings on Rose's Glassworks streets. The bottom panel is luck accounting for the same
game: those three landings were worth a whole win to Rose (+1.01), who ended the game +0.64 up on
luck.

## Repository layout

```
engine/            C++ engine: rules (game.h), observation (features.h), deal candidates (trades.h),
                   scripted bots (bots.h), tree search (search.h), C API (freehold.cpp)
freehold/          Python: board and economy (board.py, markov.py), engine bindings (engine.py), network
                   (model.py), players and deal pricing (agent.py), the model of how bots answer offers
                   (partner.py), PPO (ppo.py), search (search.py),
                   search-guided training (azero.py), luck accounting (luck.py), matches (tournament.py),
                   game records and rendering (record.py, render.py)
scripts/           training, evaluation, figures, diagrams, video, the terminal game, economy tables
tests/             rules, invariants, targets, deal choice, search, luck
weights/           the trained networks and the partner model
results/           evaluation outputs (JSON)
media/             figures, diagrams, the game video
docs/              rules, economy, model
```

## Reproducing everything

[`scripts/reproduce.sh`](scripts/reproduce.sh) runs every step from an empty checkout: build, test,
stage 1, stage 2, the choice between them, the partner model, stage 3, the final choice, stage 4,
evaluation, video and figures (about 8 hours of training and 3 of evaluation on an Apple-silicon laptop,
using about half the machine). Each step can be run on its own, e.g. `STEP=eval bash
scripts/reproduce.sh`. The three choices follow rules written down before their comparisons were run.

## License

MIT. See [LICENSE](LICENSE).
