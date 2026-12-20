#!/usr/bin/env bash
# Everything behind the write-up, from an empty checkout. About 8 hours of training and 3 hours of
# evaluation on an Apple-silicon laptop; each step can also be run on its own.
#
#   bash scripts/reproduce.sh            # all of it
#   STEP=eval bash scripts/reproduce.sh  # one step: build, test, train, search, pick, partners, bots,
#                                        # final, stage4, eval, media, figures
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
STEP=${STEP:-all}
PPO=weights/ppo.safetensors
AZ=weights/azero.safetensors
S3=weights/stage3.safetensors
S4=weights/stage4.safetensors
FINAL=weights/freehold.safetensors
G=${GAMES:-1000}
S3_HOURS=4  # the length of the learning-rate schedule; the run stops after 200 updates (about 0.9 hours)
S3_CFG='{"lr": 1e-4, "lr_end": 2e-5, "ent": 0.0, "ent_end": 0.0, "p_players": [0.1, 0.55, 0.35],
  "p_self": 0.2, "p_pool": 0.1, "bot_mix": [["shark", 0.75], ["eager", 0.15], ["saver", 0.05],
  ["random", 0.05]], "partners": "weights/partners.safetensors", "max_updates": 200, "seed": 6}'

S4_CFG='{"lr": 5e-5, "lr_end": 1e-5, "ent": 0.0, "ent_end": 0.0, "p_players": [0.05, 0.7, 0.25],
  "p_self": 0.2, "p_pool": 0.1, "bot_mix": [["shark", 0.85], ["eager", 0.1], ["saver", 0.05]],
  "partners": "weights/partners.safetensors", "seed": 11}'

run() { [[ "$STEP" == all || "$STEP" == "$1" ]]; }

if run build; then
  $PY scripts/gen_tables.py
  bash engine/build.sh
fi

if run test; then
  $PY -m pytest -q
fi

if run train; then
  # Stage 1: PPO self-play, 4.5 hours.
  $PY scripts/train.py --run runs/ppo --hours 4.5
  cp runs/ppo/latest.safetensors $PPO && cp runs/ppo/latest.safetensors.json $PPO.json
fi

if run search; then
  # Stage 2: search-guided self-play from the stage 1 network, 1.75 hours.
  $PY scripts/azero.py --init $PPO --run runs/azero --hours 1.75
  cp runs/azero/latest.safetensors $AZ && cp runs/azero/latest.safetensors.json $AZ.json
fi

# The network that stages 1 and 2 hand to stage 3: whichever is stronger head to head, luck-adjusted. Rule
# fixed before looking: keep stage 2 unless, averaged over 2, 3 and 4 players, its luck-adjusted win rate
# per seat is below an even share.
base() {
  $PY -c "
import json; r = json.load(open('results/h2h_stages.json'))['results']
edge = sum(v['a']['win_adjusted'] - 1 / v['np'] for v in r.values()) / len(r)
print('$AZ' if edge >= 0 else '$PPO')"
}

if run pick; then
  # both with the deal rule they were trained with
  $PY scripts/evaluate.py h2h --weights "$AZ?partner=0.004" --other "$PPO?partner=0.004" --games 600 --luck \
    --name h2h_stages
  echo "stage 3 starts from: $(base)"
fi

if run partners; then
  # The partner model: how the bots answer offers, learned from offers the network makes to them.
  $PY scripts/fit_partner.py --weights "$(base)" --games 3000 --out weights/partners.safetensors
fi

if run bots; then
  # Stage 3: PPO fine-tuning with most games against the scripted bots, which the network is now told
  # about, 200 updates.
  $PY scripts/train.py --run runs/stage3 --hours $S3_HOURS --threads 5 --init "$(base)" --cfg "$S3_CFG"
  cp runs/stage3/latest.safetensors $S3 && cp runs/stage3/latest.safetensors.json $S3.json
fi

if run final; then
  # Rule fixed before looking at stage 3's results: the final network is stage 3 if, against two sharks at
  # three players (8,000 games), it wins more often than the network it started from, and, head to head
  # with it, its luck-adjusted win rate per seat averaged over 2, 3 and 4 players is no more than one
  # point below an even share. Otherwise the final network is the one stage 3 started from.
  B=$(base)
  $PY scripts/evaluate.py sharks --weights $S3 --other "$B" --games 8000 --name sharks_stages
  $PY scripts/evaluate.py h2h --weights $S3 --other "$B" --games 600 --luck --name h2h_final
  pick=$($PY -c "
import json
s = json.load(open('results/sharks_stages.json'))['results']
h = json.load(open('results/h2h_final.json'))['results']
better = s['$S3 3p']['ai']['win'] > s['$B 3p']['ai']['win']
edge = sum(v['a']['win_adjusted'] - 1 / v['np'] for v in h.values()) / len(h)
print('$S3' if better and edge >= -0.01 else '$B')")
  cp "$pick" $FINAL && cp "$pick.json" $FINAL.json
  echo "final network: $pick"
fi

if run stage4; then
  # Stage 4: one more hour of PPO from the final network, mostly three-player tables against sharks.
  $PY scripts/train.py --run runs/stage4 --hours 1 --threads 5 --init $FINAL --cfg "$S4_CFG"
  # Rule fixed before looking (runs/stage4_rule.txt in the original run): the candidate is the checkpoint
  # (every 40 updates, and the last) with the best three-player rate against two sharks on tuning seeds 101
  # and 202, 4,000 games each. It replaces the final network only if, on the evaluation seed, it wins more
  # three-player games against two sharks than the final network (8,000 games), at least 57% of four-player
  # games against three, and its head-to-head edge with the final network, luck-adjusted and averaged over
  # 2, 3 and 4 players, is no more than one point below an even share.
  cand=$($PY -c "
import glob, os
from freehold.tournament import play_match
P = '?partners=weights/partners.safetensors'
cks = {int(os.path.basename(f)[5:10]): f for f in glob.glob('runs/stage4/ckpt_*.safetensors')}
us = [u for u in cks if u % 40 == 0 and u > 0] + [max(cks)]
def rate(f):
    s = 'net:' + f + P
    return sum(play_match([s, 'bot:shark', 'bot:shark'], 4000, seed=k).rate(s)[0] for k in (101, 202))
print(max((cks[u] for u in set(us)), key=rate))")
  cp "$cand" $S4 && cp "$cand.json" $S4.json
  $PY scripts/evaluate.py sharks --weights $S4 --games 8000 --name sharks_stage4
  $PY scripts/evaluate.py h2h --weights $S4 --other $FINAL --games 600 --luck --name h2h_stage4
  pick=$($PY -c "
import json
s = json.load(open('results/sharks_stage4.json'))['results']
f = json.load(open('results/sharks_stages.json'))['results']['$S3 3p']['ai']['win']
h = json.load(open('results/h2h_stage4.json'))['results']
edge = sum(v['a']['win_adjusted'] - 1 / v['np'] for v in h.values()) / len(h)
ok = s['$S4 3p']['ai']['win'] > f and s['$S4 4p']['ai']['win'] >= 0.57 and edge >= -0.01
print('$S4' if ok else '$FINAL')")
  [[ "$pick" == "$S4" ]] && cp $S4 $FINAL && cp $S4.json $FINAL.json
  echo "final network: $pick"
fi

if run eval; then
  $PY scripts/evaluate.py sharks --weights $FINAL --games 8000 --hide --name sharks_hidden
  $PY scripts/evaluate.py bots --weights $FINAL --games $G
  $PY scripts/evaluate.py bots --weights $FINAL --games $G --hide
  # stages 1 and 2 as they played at the time: the strict deal rule, no partner model
  $PY scripts/evaluate.py bots --weights "$AZ?partner=0.004" --partners '' --games $G --name bots_stage2
  $PY scripts/evaluate.py bots --weights "$PPO?partner=0.004" --partners '' --games $G --name bots_ppo
  $PY scripts/evaluate.py steps --weights $FINAL --games 4000
  $PY scripts/evaluate.py partner --weights $FINAL --games 2000
  $PY scripts/evaluate.py sharks --weights $FINAL --games 1000 --luck --name sharks_luck
  $PY scripts/evaluate.py search --weights $FINAL --sims 16 --games 400 --luck
  $PY scripts/evaluate.py search --weights $FINAL --sims 64 --games 400 --luck
  $PY scripts/evaluate.py calibration --weights $FINAL --games 500
  $PY scripts/evaluate.py luck --weights $FINAL --games 500
  # the stage-2 network as forecaster, for comparison
  $PY scripts/evaluate.py calibration --weights $AZ --games 500 --name calibration_stage2
  $PY scripts/evaluate.py luck --weights $AZ --games 500 --name luck_stage2
  $PY scripts/evaluate.py behavior --weights $FINAL --games 500 --players 4
  rm -f results/curve.json results/progress.json  # both resume from earlier points: start them afresh
  $PY scripts/evaluate.py curve --games 400
  $PY scripts/evaluate.py progress --games 400
  $PY scripts/evaluate.py ladder --games 2000
  $PY scripts/bot_ladder.py --games 4000 --threads 2 | tee results/bot_ladder.txt
fi

if run media; then
  $PY scripts/make_video.py --weights $FINAL --players 4 --pick 24 --out media/selfplay.mp4 \
    --gif media/freehold.gif --still media/board.png
fi

if run figures; then
  $PY scripts/make_figures.py
  $PY scripts/make_diagrams.py
fi
