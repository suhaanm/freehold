"""Benchmarks and analyses behind the write-up. Each part writes results/<part>.json.

    .venv/bin/python scripts/evaluate.py bots       --weights weights/freehold.safetensors
    .venv/bin/python scripts/evaluate.py h2h        --weights A --other B
    .venv/bin/python scripts/evaluate.py search     --weights A --sims 64
    .venv/bin/python scripts/evaluate.py calibration --weights A
    .venv/bin/python scripts/evaluate.py luck       --weights A
    .venv/bin/python scripts/evaluate.py behavior   --weights A
    .venv/bin/python scripts/evaluate.py ladder     (scripted bots against each other)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from freehold import board as B  # noqa: E402
from freehold import engine as E  # noqa: E402
from freehold import luck as L  # noqa: E402
from freehold.agent import TradeConfig, choose_responses, choose_trades  # noqa: E402
from freehold.tournament import load_controller, play_match  # noqa: E402

OUT = os.path.join(ROOT, "results")


def save(name: str, data: dict):
    os.makedirs(OUT, exist_ok=True)
    text = json.dumps(data, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    text = text.replace(os.path.abspath(ROOT) + "/", "")  # keep results free of machine-specific paths
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        f.write(text)
    print("wrote", os.path.join(OUT, f"{name}.json"))


def rate_dict(res, name):
    p, se = res.rate(name)
    d = dict(win=p, se=se, seats=res.seats.get(name, 0))
    if res.adjusted:
        pa, sa = res.rate_adjusted(name)
        d.update(win_adjusted=pa, se_adjusted=sa)
    return d


# ------------------------------------------------------------------------------------------ strength

def netspec(w: str, a) -> str:
    """A network player; with a partner model it uses it when proposing deals to scripted bots."""
    return f"net:{w}" + (("&" if "?" in w else "?") + f"partners={a.partners}" if a.partners else "")


def part_bots(a):
    net = netspec(a.weights, a)
    lineups = {
        "2p vs shark": [net, "bot:shark"],
        "3p vs 2 shark": [net, "bot:shark", "bot:shark"],
        "4p vs 3 shark": [net, "bot:shark", "bot:shark", "bot:shark"],
        "4p vs shark+eager+saver": [net, "bot:shark", "bot:eager", "bot:saver"],
        "2p vs eager": [net, "bot:eager"],
        "4p vs 3 eager": [net, "bot:eager", "bot:eager", "bot:eager"],
        "4p vs 3 random": [net, "bot:random", "bot:random", "bot:random"],
    }
    out = {}
    for k, specs in lineups.items():
        t0 = time.time()
        r = play_match(specs, a.games, threads=a.threads, seed=a.seed, envs=256, styles=not a.hide)
        out[k] = dict(np=len(specs), games=r.games, fair=1 / len(specs), rounds=float(np.mean(r.rounds)),
                      trades=float(np.mean(r.trades)), capped=r.capped / r.games, ai=rate_dict(r, net),
                      seconds=time.time() - t0)
        print(f"{k:28s} AI {out[k]['ai']['win'] * 100:5.1f}% ± {out[k]['ai']['se'] * 100:.1f}  "
              f"(fair {100 / len(specs):.0f}%)  rounds {out[k]['rounds']:.0f}", flush=True)
    save(a.name or ("bots_hidden" if a.hide else "bots"), dict(weights=a.weights, games=a.games, styles=not a.hide,
                                                             partners=a.partners, results=out))


def _log_hours(path, key):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            out[r[key]] = r["hours"]
    return out


def _checkpoints():
    """Saved checkpoints of both stages on a fixed grid: (stage, step, path, hours of training)."""
    import glob
    ppo_h = _log_hours(os.path.join(ROOT, "runs/ppo/log.jsonl"), "update")
    az_h = _log_hours(os.path.join(ROOT, "runs/azero/log.jsonl"), "iter")
    ppo_end = max(ppo_h.values()) if ppo_h else 0.0
    cks = []
    ppo = {int(os.path.basename(f)[5:10]): f for f in glob.glob(os.path.join(ROOT, "runs/ppo/ckpt_*.safetensors"))}
    if ppo:
        last = max(ppo)
        # a fixed grid, so points measured while training was still running stay on it
        want = [0, 10, 20, 30, 40, 60, 80, 100] + list(range(150, last + 1, 70)) + [last]
        for u in sorted(set(want)):
            k = min(ppo, key=lambda x: abs(x - u))
            cks.append(("ppo", k, ppo[k], ppo_h.get(k, ppo_h.get(k + 1, 0.0))))
    az = {int(os.path.basename(f)[5:9]): f for f in glob.glob(os.path.join(ROOT, "runs/azero/iter_*.safetensors"))}
    for it in sorted(az):
        if it % 20 == 0 or it == max(az):
            cks.append(("search", it, az[it], ppo_end + az_h.get(it, 0.0)))
    # stage 3: fine-tuning against the bots, from the stage-2 network
    s3_h = _log_hours(os.path.join(ROOT, "runs/stage3/log.jsonl"), "update")
    az_end = ppo_end + (max(az_h.values()) if az_h else 0.0)
    s3 = {int(os.path.basename(f)[5:10]): f for f in glob.glob(os.path.join(ROOT, "runs/stage3/ckpt_*.safetensors"))}
    for u in sorted(s3):
        if u % 100 == 0 or u == max(s3):
            cks.append(("bots", u, s3[u], az_end + s3_h.get(u, s3_h.get(u + 1, 0.0))))
    return cks


def _over_checkpoints(a, name, opponents, sizes, skip=()):
    """Play every checkpoint against fixed opponents (resumable: finished points are kept)."""
    path = os.path.join(OUT, f"{name}.json")
    done = json.load(open(path))["points"] if os.path.exists(path) else []
    have = {(d["stage"], d["step"]) for d in done}
    for stage, step, f, hours in _checkpoints():
        if (stage, step) in have or (stage, step) in skip:
            continue
        net = netspec(f, a) if opponents.startswith("bot:") else f"net:{f}"
        row = dict(stage=stage, step=step, hours=hours)
        for n in sizes:
            r = play_match([net] + [opponents] * (n - 1), a.games, threads=a.threads, seed=a.seed + step, envs=256)
            row[f"{n}p"] = rate_dict(r, net)
        done.append(row)
        print(f"{stage} {step:5d} {hours:5.2f}h  " + "  ".join(f"{n}p {row[f'{n}p']['win'] * 100:5.1f}%"
                                                         for n in sizes), flush=True)
        save(name, dict(games=a.games, opponent=opponents, partners=a.partners, points=done))


def part_curve(a):
    """Strength against the shark bot over training, from saved checkpoints."""
    _over_checkpoints(a, a.name or "curve", "bot:shark", (2, 3, 4))


def part_progress(a):
    """Checkpoints against one fixed network (the end of stage 1): progress the bots stop showing."""
    ref = a.other or os.path.join(ROOT, "weights/ppo.safetensors")
    _over_checkpoints(a, a.name or "progress", f"net:{ref}", (2, 4), skip={("ppo", 0)})


def part_ladder(a):
    bots = ["shark", "eager", "saver", "random"]
    out = {}
    for n in (2, 4):
        for b in bots:
            for o in bots:
                if b == o:
                    continue
                specs = [f"bot:{b}"] + [f"bot:{o}"] * (n - 1)
                r = play_match(specs, a.games, threads=a.threads, seed=a.seed, envs=512)
                out[f"{n}p {b} vs {o}"] = dict(np=n, win=rate_dict(r, specs[0]), rounds=float(np.mean(r.rounds)))
                print(f"{n}p {b:6s} vs {o:6s}: {out[f'{n}p {b} vs {o}']['win']['win'] * 100:5.1f}%", flush=True)
    save("ladder", out)


def part_h2h(a):
    A, Bn = f"net:{a.weights}", f"net:{a.other}"
    out = {}
    for n, specs in ((2, [A, Bn]), (4, [A, Bn, A, Bn]), (3, [A, Bn, Bn])):
        r = play_match(specs, a.games, threads=a.threads, seed=a.seed, envs=256,
                       luck=a.weights.split("?")[0] if a.luck else None)
        out[f"{n}p"] = dict(np=n, specs=specs, a=rate_dict(r, A), b=rate_dict(r, Bn), rounds=float(np.mean(r.rounds)),
                            trades=float(np.mean(r.trades)))
        print(f"{n}p: {a.weights} {out[f'{n}p']['a']}", flush=True)
    save(a.name or "h2h", dict(a=a.weights, b=a.other, results=out))


def part_sharks(a):
    """The main benchmark, for one network or two: three and four players against sharks only. With --luck
    every game also gets luck accounting, all of it forecast by the same network (--other if given), so
    the adjusted rates of the two networks are directly comparable."""
    nets = [a.weights] + ([a.other] if a.other else [])
    out = {}
    for w in nets:
        for n in (3, 4):
            A = netspec(w, a)
            r = play_match([A] + ["bot:shark"] * (n - 1), a.games, threads=a.threads, seed=a.seed, envs=256,
                           luck=(a.other or a.weights).split("?")[0] if a.luck else None, styles=not a.hide)
            out[f"{w} {n}p"] = dict(weights=w, np=n, fair=1 / n, ai=rate_dict(r, A))
            if a.luck:  # per game: did the network win, and its total luck
                out[f"{w} {n}p"]["games"] = [[int(g[1] == g[0].index(A)), float(g[2][g[0].index(A)])]
                                             for g in r.per_game]
            print(f"{w} {n}p vs sharks {out[f'{w} {n}p']['ai']}", flush=True)
    save(a.name or "sharks", dict(nets=nets, games=a.games, styles=not a.hide, partners=a.partners, results=out))


def part_steps(a):
    """What each change did against the main benchmark: three and four players against sharks only, the
    same games (seeds) for every step, luck-adjusted with one forecaster (--weights)."""
    P = f"partners={a.partners}"
    az = os.path.join(ROOT, "weights/azero.safetensors")
    s3 = open(a.weights, "rb").read() != open(az, "rb").read()  # is the final network stage 3?
    steps = [("stage 1", "weights/ppo.safetensors?partner=0.004", True),
             ("stage 2", "weights/azero.safetensors?partner=0.004", True),
             ("new deal rule", "weights/azero.safetensors", True),
             ("partner model", f"weights/azero.safetensors?{P}", True)]
    if s3:
        steps.append(("stage 3", f"{a.weights}?{P}", True))
    steps.append(("stage 3, not told who the bots are" if s3 else "not told who the bots are",
                  f"{a.weights}?{P}", False))
    out = []
    for label, spec, styles in steps:
        row = dict(step=label, spec=spec, styles=styles)
        for n in (3, 4):
            A = f"net:{spec}"
            r = play_match([A] + ["bot:shark"] * (n - 1), a.games, threads=a.threads, seed=a.seed, envs=256,
                           luck=a.weights.split("?")[0] if a.luck else None, styles=styles)
            row[f"{n}p"] = rate_dict(r, A)
        out.append(row)
        print(f"{label:36s} " + "  ".join(f"{n}p {row[f'{n}p']['win'] * 100:5.1f}%" for n in (3, 4)), flush=True)
        save(a.name or "steps", dict(games=a.games, steps=out))


def part_partner(a):
    """The partner model at work: three players, the network against two sharks, offers made with and
    without the model (no exploration), and how well its chances match the answers the sharks gave."""
    from freehold.partner import PartnerModel, collect
    m = PartnerModel.load(a.partners)
    meta = json.load(open(a.partners + ".json"))
    out = dict(fit=meta.get("fit"), games=a.games)
    for name, pm in (("usual rule", None), ("partner model", m)):
        x, y, _ = collect(a.weights, [["shark", "shark"]], a.games, explore=0.0, threads=a.threads, seed=a.seed,
                          partners=pm, log=None)
        p = m.prob(x)
        edges = np.linspace(0, 1, 11)
        k = np.clip(np.digitize(p, edges) - 1, 0, 9)
        bins = [dict(lo=float(edges[i]), hi=float(edges[i + 1]), n=int((k == i).sum()),
                     predicted=float(p[k == i].mean()) if (k == i).any() else None,
                     actual=float(y[k == i].mean()) if (k == i).any() else None) for i in range(10)]
        h = np.linspace(0, 1, 21)
        out[name] = dict(offers=int(len(y)), offers_per_game=len(y) / a.games, signed_per_game=float(y.sum()) / a.games,
                         accept_rate=float(y.mean()), accuracy=float(np.mean((p > 0.5) == (y > 0.5))), bins=bins,
                         hist_edges=h.tolist(), hist_accepted=np.histogram(p[y > 0], h)[0].tolist(),
                         hist_refused=np.histogram(p[y == 0], h)[0].tolist())
        print(f"{name:14s} offers/game {len(y) / a.games:.2f}  signed/game {y.sum() / a.games:.2f}  "
              f"accepted {y.mean() * 100:.1f}%  model accuracy {out[name]['accuracy'] * 100:.1f}%", flush=True)
    save(a.name or "partner", out)


def part_search(a):
    S, N = f"search:{a.weights}?sims={a.sims}&threads={a.threads}", f"net:{a.weights}"
    out = {}
    for n, specs in ((2, [S, N]), (4, [S, N, N, N])):
        t0 = time.time()
        r = play_match(specs, a.games if n == 2 else a.games // 2, threads=a.threads, seed=a.seed, envs=128,
                       luck=a.weights.split("?")[0] if a.luck else None)
        out[f"{n}p"] = dict(np=n, sims=a.sims, search=rate_dict(r, S), net=rate_dict(r, N), fair=1 / n,
                            seconds=time.time() - t0, games=r.games)
        print(f"{n}p search({a.sims}) {out[f'{n}p']['search']}  {time.time() - t0:.0f}s", flush=True)
    save(a.name or f"search_{a.sims}", dict(weights=a.weights, results=out))


# ------------------------------------------------------------------------------------------ self-play studies

def selfplay(weights, n, games, threads, seed, on_policy=None, on_trade=None, on_respond=None, luck=False):
    """Self-play with the network in every seat (greedy moves). Calls hooks at each external decision.

    Returns per-game dicts (winner, rounds, and, with luck=True, total luck per seat)."""
    ctl = load_controller(weights)
    v = E.VecEnv(games, threads)
    rng = np.random.default_rng(seed)
    if luck:
        L.enable_log(v, True)
    v.reset(np.arange(games), [n] * games, np.zeros((games, E.MAXP), int), rng.integers(1, 2**63, games, dtype=np.uint64),
            200, True)
    cfg = TradeConfig()
    done = np.zeros(games, bool)
    results = [None] * games
    while not done.all():
        info = v.info()
        for e in np.flatnonzero((info[:, 0] == E.DK_OVER) & ~done):
            done[e] = True
            res = dict(winner=int(info[e, 4]), rounds=int(info[e, 6]), trades=int(info[e, 11]), capped=int(info[e, 8]))
            if luck:
                gl, cl = L.take_log(v, int(e))
                lk, _, _, kind = L.event_luck(ctl, v, gl, cl, n)
                res["luck"] = lk[:, :n].sum(0).tolist()
                res["luck_by_kind"] = {E.PHASES[k]: lk[kind == k, :n].sum(0).tolist() for k in np.unique(kind)}
                res["abs_luck_events"] = np.abs(lk[:, :n]).max(1).tolist()
            results[e] = res
        live = np.flatnonzero(info[:, 0] != E.DK_OVER)
        if not len(live):
            break
        acts = np.zeros(len(live), np.int32)
        pos = {int(e): k for k, e in enumerate(live)}
        kinds = info[live, 0]
        pol = live[kinds == E.DK_POLICY]
        if len(pol):
            obs, mask = v.obs(pol)
            act, _, win, probs = ctl.act(obs, mask, rng, greedy=True, return_probs=True)
            acts[[pos[int(e)] for e in pol]] = act
            if on_policy:
                on_policy(v, info, pol, act, win, probs)
        tr = live[kinds == E.DK_TRADE]
        if len(tr):
            counts, offsets, obs, desc = v.trade_obs(tr)
            w = ctl.win(obs)
            details = []
            ch = choose_trades(w, counts, offsets, desc, cfg, None, details)
            acts[[pos[int(e)] for e in tr]] = ch
            if on_trade:
                on_trade(v, info, tr, details)
        rs = live[kinds == E.DK_RESPOND]
        if len(rs):
            w = ctl.win(v.respond_obs(rs))
            acc = choose_responses(w, cfg)
            acts[[pos[int(e)] for e in rs]] = acc
            if on_respond:
                on_respond(v, info, rs, w, acc)
        v.step(live, acts)
    return results


def part_calibration(a):
    out = {}
    for n in (2, 3, 4):
        rows = defaultdict(list)  # env -> [(seat, own forecast, other seat, other's forecast of itself)]

        def hook(v, info, pol, act, win, probs):
            obs2, seat2 = v.obs_other(pol, np.random.default_rng(len(rows)))
            w2 = load_controller(a.weights).win(obs2)
            for j, e in enumerate(pol):
                rows[int(e)].append((int(info[e, 2]), win[j].copy(), int(seat2[j]), w2[j].copy()))

        res = selfplay(a.weights, n, a.games, a.threads, a.seed, on_policy=hook)
        own_p, own_y, view_gap = [], [], []
        for e, rr in rows.items():
            w = res[e]["winner"]
            for s, wv, s2, wv2 in rr:
                for r in range(n):
                    own_p.append(wv[r])
                    own_y.append(float(w == (s + r) % n))
                # agreement between views: decider's forecast of seat s2 vs s2's own forecast of itself
                view_gap.append(wv[(s2 - s) % n] - wv2[0])
        p, y = np.array(own_p), np.array(own_y)
        bins = np.linspace(0, 1, 11)
        idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
        table = [dict(lo=float(bins[b]), hi=float(bins[b + 1]), n=int((idx == b).sum()),
                      forecast=float(p[idx == b].mean()) if (idx == b).any() else None,
                      actual=float(y[idx == b].mean()) if (idx == b).any() else None) for b in range(10)]
        brier = float(((p - y) ** 2).mean())
        base = float(((1 / n - y) ** 2).mean())
        out[f"{n}p"] = dict(bins=table, brier=brier, brier_uniform=base, skill=1 - brier / base,
                            view_gap_mean=float(np.mean(view_gap)), view_gap_abs=float(np.mean(np.abs(view_gap))),
                            decisions=len(view_gap))
        print(f"{n}p brier {brier:.4f} (uniform {base:.4f}), view gap {np.mean(np.abs(view_gap)):.3f}", flush=True)
    save(a.name or "calibration", dict(weights=a.weights, results=out))


def part_luck(a):
    out = {}
    for n in (2, 4):
        res = selfplay(a.weights, n, a.games, a.threads, a.seed, luck=True)
        y = np.array([[float(r["winner"] == s) for s in range(n)] for r in res])
        lk = np.array([r["luck"] for r in res])
        adj = y - lk
        by_kind = defaultdict(list)
        for r in res:
            for k, v in r["luck_by_kind"].items():
                by_kind[k].append(np.var(v))
        ev = np.concatenate([np.array(r["abs_luck_events"]) for r in res])
        out[f"{n}p"] = dict(
            games=len(res), var_result=float(y.var()), var_luck=float(lk.var()), var_adjusted=float(adj.var()),
            share_explained=float(1 - adj.var() / y.var()),
            corr_luck_result=float(np.corrcoef(lk.ravel(), y.ravel())[0, 1]),
            mean_luck_winner=float(np.mean([lk[i, int(r["winner"])] for i, r in enumerate(res)])),
            events_per_game=float(len(ev) / len(res)),
            event_abs_luck_quantiles={q: float(np.quantile(ev, q)) for q in (0.5, 0.9, 0.99, 0.999)},
            luck_hist=np.histogram(lk.ravel(), bins=40, range=(-1, 1))[0].tolist(),
            games_needed_ratio=float(y.var() / adj.var()),
            mean_rounds=float(np.mean([r["rounds"] for r in res])))
        print(f"{n}p: luck explains {out[f'{n}p']['share_explained'] * 100:.0f}% of result variance; "
              f"variance ratio {out[f'{n}p']['games_needed_ratio']:.2f}", flush=True)
    save(a.name or "luck", dict(weights=a.weights, results=out))


def part_behavior(a):
    """What the network does: buying, bidding, building, the Lockup, mortgages, trades."""
    n = a.players
    T = E.tables()
    st = defaultdict(lambda: defaultdict(list))
    trade_points = []
    offers = []
    pending = {}  # env -> index of its offer awaiting a response

    def snap(v, e):
        return E.parse_snapshot(v.snapshot(int(e)))

    def on_policy(v, info, pol, act, win, probs):
        for j, e in enumerate(pol):
            ph = int(info[e, 1])
            a_ = int(act[j])
            if ph == E.PH["buy"]:
                s = snap(v, e)
                d = s["decider"]
                pos = int(s["pos"][d])
                g = int(T["group"][pos])
                st["buy"][g].append(int(a_ == E.A_BUY))
                st["buy_p"][g].append(float(probs[j, E.A_BUY]))
            elif ph == E.PH["auction"]:
                s = snap(v, e)
                pos = s["auc_prop"]
                lvl = a_ - E.A_BID
                st["bid"][int(T["group"][pos])].append(E.bid_amount(pos, lvl) / T["price"][pos])
                if lvl > 0:
                    st["bid_pos"][int(T["group"][pos])].append(E.bid_amount(pos, lvl) / T["price"][pos])
            elif ph == E.PH["jail"]:
                st["jail"][min(int(info[e, 6]) // 10, 9)].append(int(a_ in (E.A_PAY_JAIL, E.A_PASS_JAIL)))
            elif ph == E.PH["manage"]:
                if E.A_BUILD <= a_ < E.A_SELL:
                    s = snap(v, e)
                    pos = B.STREETS[a_ - E.A_BUILD]
                    st["build_level"][int(s["houses"][pos]) + 1].append(1)
                    st["build_group"][int(T["group"][pos])].append(int(s["houses"][pos]) + 1)
                elif E.A_MORT <= a_ < E.A_UNMORT:
                    st["manage_kind"]["mortgage"].append(1)
                elif a_ >= E.A_UNMORT:
                    st["manage_kind"]["unmortgage"].append(1)
                elif E.A_SELL <= a_ < E.A_MORT:
                    st["manage_kind"]["sell"].append(1)
                elif a_ == E.A_END:
                    st["manage_kind"]["end"].append(1)
                if np.random.random() < 0.01:  # houses standing on whole districts, sampled over the game
                    s = snap(v, e)
                    for g in range(B.N_GROUPS):
                        mem = B.GROUP_MEMBERS[g]
                        own = set(int(s["owner"][x]) for x in mem)
                        if len(own) == 1 and -1 not in own:
                            st["standing"][min(int(info[e, 6]) // 10, 9)].append(float(np.mean(s["houses"][mem])))
            elif ph == E.PH["raise"]:
                st["manage_kind"]["raise"].append(1)

    def on_trade(v, info, tr, details):
        for e, d in zip(tr, details):
            if len(trade_points) < 60000:
                for k in range(len(d["g_me"])):
                    trade_points.append((float(d["g_me"][k]), float(d["g_partner"][k]), int(k == d["choice"])))
            if d["choice"] >= 0:
                row = d["desc"][d["choice"]]
                give, get = int(row[5]), int(row[6])
                s = snap(v, e)
                me, partner = int(info[e, 2]), int(row[0])
                own = s["owner"].copy()
                for i, x in enumerate(B.PROPERTIES):
                    if (give >> i) & 1:
                        own[x] = partner
                    if (get >> i) & 1:
                        own[x] = me
                done = lambda q: [g for g in range(B.N_GROUPS)  # noqa: E731
                                  if all(own[x] == q for x in B.GROUP_MEMBERS[g])
                                  and not all(s["owner"][x] == q for x in B.GROUP_MEMBERS[g])]
                offers.append(dict(cash=int(row[2]), give=bin(give).count("1"), get=bin(get).count("1"),
                                   g_me=float(d["g_me"][d["choice"]]), g_partner=float(d["g_partner"][d["choice"]]),
                                   round=int(info[e, 6]), completes_me=done(me), completes_partner=done(partner)))
                pending[int(e)] = len(offers) - 1

    def on_respond(v, info, rs, w, acc):
        for j, e in enumerate(rs):
            st["accept"]["all"].append(int(acc[j]))
            k = pending.pop(int(e), None)
            if k is not None:
                offers[k]["accepted"] = int(acc[j])

    res = selfplay(a.weights, n, a.games, a.threads, a.seed, on_policy, on_trade, on_respond)
    summ = lambda d: {str(k): dict(mean=float(np.mean(v)), n=len(v)) for k, v in sorted(d.items())}  # noqa: E731
    acc = [o for o in offers if o.get("accepted") == 1]
    kinds = dict(both=sum(bool(o["completes_me"]) and bool(o["completes_partner"]) for o in acc),
                 proposer=sum(bool(o["completes_me"]) and not o["completes_partner"] for o in acc),
                 partner=sum(bool(o["completes_partner"]) and not o["completes_me"] for o in acc),
                 neither=sum(not o["completes_me"] and not o["completes_partner"] for o in acc))
    completed = defaultdict(int)
    for o in acc:
        for g in o["completes_me"] + o["completes_partner"]:
            completed[B.GROUPS[g].name] += 1
    out = dict(players=n, games=len(res), rounds=float(np.mean([r["rounds"] for r in res])),
               trades_per_game=float(np.mean([r["trades"] for r in res])),
               capped=float(np.mean([r["capped"] for r in res])),
               buy=summ(st["buy"]), buy_p=summ(st["buy_p"]), bid=summ(st["bid"]), bid_pos=summ(st["bid_pos"]), jail_leave=summ(st["jail"]),
               build_level={str(k): len(v) for k, v in sorted(st["build_level"].items())},
               build_group=summ(st["build_group"]), standing=summ(st["standing"]),
               manage={k: len(v) for k, v in st["manage_kind"].items()}, accept=summ(st["accept"]),
               offers=offers[:3000], trade_points=trade_points[:30000], deal_kinds=kinds,
               districts_completed=dict(completed), offers_made=len(offers), offers_accepted=len(acc),
               group_names=[g.name for g in B.GROUPS] + ["Lines", "Utilities"])
    print(json.dumps({k: out[k] for k in ("rounds", "trades_per_game", "deal_kinds", "districts_completed",
                                           "offers_made", "offers_accepted", "bid", "jail_leave", "build_level",
                                           "manage", "accept")}, default=str)[:3000])
    save(a.name or f"behavior_{n}p", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part")
    ap.add_argument("--weights", default="weights/freehold.safetensors")
    ap.add_argument("--other", default="")
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sims", type=int, default=64)
    ap.add_argument("--players", type=int, default=4)
    ap.add_argument("--luck", action="store_true")
    ap.add_argument("--hide", action="store_true", help="bots: do not tell the network which seats are bots")
    ap.add_argument("--name", default="")
    ap.add_argument("--partners", default="weights/partners.safetensors",
                    help="partner model the network uses when proposing deals to bots ('' for none)")
    a = ap.parse_args()
    globals()[f"part_{a.part}"](a)


if __name__ == "__main__":
    main()
