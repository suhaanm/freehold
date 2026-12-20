"""Figures for the write-up, from results/*.json and the training logs. Writes media/*.png.

    .venv/bin/python scripts/make_figures.py
"""
from __future__ import annotations

import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from freehold import board as B  # noqa: E402
from freehold import markov  # noqa: E402

RES = os.path.join(ROOT, "results")
MEDIA = os.path.join(ROOT, "media")

SURFACE = "#111a2d"
TEXT = "#e8e6e1"
TEXT2 = "#9aa3b5"
GRID = "#26314a"
NEUTRAL = "#7d8799"
S = ["#338ced", "#e76624", "#00a888", "#d28e05"]  # categorical slots, validated on SURFACE

for name in ("Avenir Next", "Avenir", "Helvetica Neue"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 11, "axes.titlesize": 13,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12, "legend.frameon": False,
    "legend.fontsize": 10, "lines.linewidth": 2, "lines.solid_capstyle": "round",
})


def load(name):
    p = os.path.join(RES, f"{name}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def read_log(path, min_games=300):
    """Log rows in order. A resumed run rewrites the updates after its last save, and its running averages
    start over, so rows whose averages rest on fewer than min_games games are dropped."""
    rows = {}
    if not os.path.exists(path):
        return []
    for line in open(path):
        r = json.loads(line)
        rows[r.get("update", r.get("iter"))] = r
    out = [rows[k] for k in sorted(rows)]
    return [r for r in out if r.get("win_bots_4p_n", min_games) >= min_games]


def save(fig, name):
    os.makedirs(MEDIA, exist_ok=True)
    fig.savefig(os.path.join(MEDIA, name), dpi=160, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("wrote", os.path.join(MEDIA, name))


def end_label(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", color=TEXT, fontsize=10,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.0))
    ax.plot([x], [y], "o", color=color, ms=5)


def district_colors():
    return [g.color for g in B.GROUPS] + [NEUTRAL, NEUTRAL]


# ------------------------------------------------------------------------------------------ training

def _checkpoint_lines(ax, data, sizes, colors):
    pts = sorted(data["points"], key=lambda d: d["hours"])
    h = np.array([d["hours"] for d in pts])
    for n, c in zip(sizes, colors):
        y = np.array([d[f"{n}p"]["win"] for d in pts])
        e = np.array([1.96 * d[f"{n}p"]["se"] for d in pts])
        ax.fill_between(h, y - e, y + e, color=c, alpha=0.18, lw=0)
        ax.plot(h, y, color=c, lw=2, marker="o", ms=3.5)
        ax.axhline(1 / n, color=c, lw=1, ls=(0, (3, 3)), alpha=0.7)
        end_label(ax, h[-1], y[-1], f"{n} players", c)


def fig_training():
    ppo = read_log(os.path.join(ROOT, "runs/ppo/log.jsonl"))
    az = read_log(os.path.join(ROOT, "runs/azero/log.jsonl"))
    s3 = read_log(os.path.join(ROOT, "runs/stage3/log.jsonl"))
    if not ppo:
        return
    h_end = ppo[-1]["hours"]
    az_end = h_end + (az[-1]["hours"] if az else 0.0)
    curve, progress = load("curve"), load("progress")
    if progress:
        fig, axes = plt.subplots(2, 2, figsize=(14, 9), gridspec_kw=dict(hspace=0.45, wspace=0.25))
        axes = axes.ravel()
        ax_bot, ax_ref, ax_tr, ax_rd = axes
    else:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw=dict(width_ratios=[1.5, 1, 1], wspace=0.28))
        ax_bot, ax_tr, ax_rd = axes
        ax_ref = None
    ax = ax_bot
    if curve:
        _checkpoint_lines(ax, curve, (2, 3, 4), S)
    else:
        for n, c in zip((2, 3, 4), S):
            key = f"win_bots_{n}p"
            h = [r["hours"] for r in ppo if key in r]
            y = [r[key] for r in ppo if key in r]
            if az:
                h += [h_end + r["hours"] for r in az if f"bots_{n}p" in r]
                y += [r[f"bots_{n}p"] for r in az if f"bots_{n}p" in r]
            ax.plot(h, y, color=c, lw=2)
            ax.axhline(1 / n, color=c, lw=1, ls=(0, (3, 3)), alpha=0.7)
            end_label(ax, h[-1], y[-1], f"{n} players", c)
    two_lines = bool(curve and curve.get("partners"))
    pad = 40 if curve else 26
    ax.set_title("Checkpoints against the shark bot" if curve else "Against scripted bots during training", pad=pad)
    note = (f"one checkpoint vs sharks in every other seat; {curve['games']} games a point, 95% band\n"
            if curve else "") + "dashed: an even share"
    if two_lines:
        note += "; every checkpoint plays deals with the final rule and partner model"
    ax.text(0, 1.015, note, transform=ax.transAxes, color=TEXT2, fontsize=9, va="bottom")
    if ax_ref is not None:
        _checkpoint_lines(ax_ref, progress, (2, 4), (S[0], S[2]))
        ax_ref.set_title("Checkpoints against the end of stage 1", pad=pad)
        ax_ref.text(0, 1.015, f"one checkpoint vs the stage-1 network in every other seat; {progress['games']} "
                    "games a point, 95% band", transform=ax_ref.transAxes, color=TEXT2, fontsize=9, va="bottom")
    for ax in (ax_bot, ax_ref):
        if ax is None:
            continue
        if az:
            ax.axvline(h_end, color=NEUTRAL, lw=1)
            ax.text(h_end + 0.04, 0.03, "search-\nguided", color=TEXT2, fontsize=9, va="bottom")
        if s3:
            ax.axvline(az_end, color=NEUTRAL, lw=1)
            ax.text(az_end + 0.04, 0.03, "against\nthe bots", color=TEXT2, fontsize=9, va="bottom")
        ax.set_ylim(0, 1)
        ax.set_xlabel("hours of training")
        ax.set_ylabel("win rate")
    for ax, key, title, ylab in ((ax_tr, "trades_4p", "Deals per 4-player game", "accepted deals (running average)"),
                                 (ax_rd, "rounds_4p", "Length of a 4-player game", "rounds (running average)")):
        h = [r["hours"] for r in ppo if key in r]
        y = [r[key] for r in ppo if key in r]
        if az:
            # skip the first stage-2 rows, whose running averages cover only a handful of games
            h += [h_end + r["hours"] for r in az if key in r and r.get("games", 0) >= 400]
            y += [r[key] for r in az if key in r and r.get("games", 0) >= 400]
        ax.plot(h, y, color=S[0])
        if s3:
            # stage 3 plays mostly against bots: a different mix of tables, drawn apart
            h3 = [az_end + r["hours"] for r in s3 if key in r and r.get("games", 0) >= 400]
            y += (y3 := [r[key] for r in s3 if key in r and r.get("games", 0) >= 400])
            ax.plot(h3, y3, color=S[0], ls=(0, (2, 2)))
            ax.axvline(az_end, color=NEUTRAL, lw=1)
        if az:
            ax.axvline(h_end, color=NEUTRAL, lw=1)
        ax.set_title(title)
        ax.set_xlabel("hours of training")
        ax.set_ylabel(ylab)
        ax.set_ylim(0, max(y) * 1.15)
    save(fig, "training.png")


# ------------------------------------------------------------------------------------------ strength

def fig_strength():
    final = load("bots")
    if not final:
        return
    # Fixed order and colour per stage, so a missing file never repaints the others.
    series = [(final, "final network", S[0]), (load("bots_hidden"), "final, not told which seats are bots", S[2]),
              (load("bots_stage2"), "after stage 2, as it played then", S[1]),
              (load("bots_ppo"), "after stage 1, as it played then", S[3])]
    series = [x for x in series if x[0]]
    keys = list(final["results"])
    n = len(series)
    fig, ax = plt.subplots(figsize=(10, (0.32 + 0.2 * n) * len(keys) + 1.6))
    yy = np.arange(len(keys))[::-1] * (0.5 + 0.22 * n)
    band = 0.24 * n
    h = band / n
    for j, (data, label, c) in enumerate(series):
        w = [data["results"][k]["ai"]["win"] for k in keys]
        e = [1.96 * data["results"][k]["ai"]["se"] for k in keys]
        off = band / 2 - h * (j + 0.5)
        ax.barh(yy + off, w, height=h - 0.03, color=c, xerr=e, error_kw=dict(ecolor=TEXT2, lw=1, capsize=0),
                label=label)
        for y_, w_ in zip(yy + off, w):
            ax.text(1.03, y_, f"{w_ * 100:.0f}%", va="center", color=TEXT if j == 0 else TEXT2,
                    fontsize=9.5 if n > 2 else 10.5, fontweight="bold" if j == 0 else "normal")
    for y_, k in zip(yy, keys):
        f = final["results"][k]["fair"]
        ax.plot([f, f], [y_ - band / 2 - 0.04, y_ + band / 2 + 0.04], color=TEXT, lw=2)
    ax.set_yticks(yy, keys)
    ax.set_xlim(0, 1.1)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("win rate of the network (white tick: an even share of the table)")
    ax.set_title(f"The network against scripted bots ({final['games']} games per table, 95% intervals)")
    ax.grid(axis="y", visible=False)
    if n > 1:
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
        ax.set_title(ax.get_title(loc="left"), loc="left", pad=20 + 17 * ((n + 1) // 2))
    save(fig, "strength.png")


def fig_steps():
    """What each change did against the main benchmark (three and four players, sharks only)."""
    d = load("steps")
    if not d:
        return
    steps = d["steps"]
    x = np.arange(len(steps))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    told = np.array([r.get("styles", True) for r in steps])
    for k, c, fair, label in (("3p", S[0], 1 / 3, "3 players: network vs 2 sharks"),
                              ("4p", S[1], 1 / 4, "4 players: network vs 3 sharks")):
        y = np.array([r[k].get("win_adjusted", r[k]["win"]) for r in steps])
        e = np.array([1.96 * r[k].get("se_adjusted", r[k]["se"]) for r in steps])
        ax.errorbar(x, y, yerr=e, fmt="none", ecolor=c, elinewidth=1.5, capsize=0)
        ax.plot(x[told], y[told], color=c, marker="o", ms=8, mec=SURFACE, mew=2, lw=2, label=label)
        if (~told).any():  # a variant of the last step, not a further step: hollow and not joined
            ax.plot(x[~told], y[~told], ls="none", marker="o", ms=8, mfc=SURFACE, mec=c, mew=2)
        ax.axhline(fair, color=c, lw=1, ls=(0, (3, 3)))
        ax.text(-0.35, fair + 0.008, f"even share at {k[0]} players", va="bottom", ha="left", color=TEXT2,
                fontsize=9)
        for xi, yi in zip(x, y):
            ax.text(xi, yi + 0.035, f"{yi * 100:.0f}%", ha="center", va="bottom", color=TEXT, fontsize=9.5)
    ax.set_xticks(x, [r["step"].replace(", ", ",\n") for r in steps], fontsize=9.5)
    ax.set_xlim(-0.4, len(steps) - 0.1)
    ax.set_ylim(0.15, 1.0)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0], ["25%", "50%", "75%", "100%"])
    adj = "luck-adjusted " if "win_adjusted" in steps[0]["3p"] else ""
    ax.set_ylabel(f"{adj}win rate of the network")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    ax.set_title(f"Against the shark bot, one change at a time ({d['games']} games per point, 95% intervals)",
                 loc="left", pad=30)
    save(fig, "steps.png")


def fig_partner():
    d = load("partner")
    if not d:
        return
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.35))
    u = d["usual rule"]  # offers the network made without the model: a fair test of its estimates
    h = np.array(u["hist_edges"])
    mid, wd = (h[1:] + h[:-1]) / 2, (h[1] - h[0]) * 0.9
    ax.bar(mid - wd / 4, u["hist_refused"], width=wd / 2, color=S[3], label="refused")
    ax.bar(mid + wd / 4, u["hist_accepted"], width=wd / 2, color=S[0], label="signed")
    ax.set_yscale("log")
    ax.set_xlim(0, 1)
    ax.set_xlabel("the model's chance that the sharks sign")
    ax.set_ylabel("offers (log scale)")
    ax.set_title(f"{u['offers']:,} offers to sharks: estimate and answer", loc="left")
    ax.text(0.5, 0.97, f"right {u['accuracy'] * 100:.1f}% of the time", transform=ax.transAxes, ha="center",
            va="top", color=TEXT, fontsize=10)
    ax.legend(loc="center", bbox_to_anchor=(0.5, 0.72))
    ax.grid(axis="x", visible=False)
    rules = ("usual rule", "partner model")
    yy = np.array([1, 0])
    for j, (k, label) in enumerate((("offers_per_game", "offered"), ("signed_per_game", "signed"))):
        v = [d[r][k] for r in rules]
        bx.barh(yy + (0.2 if j == 0 else -0.2), v, height=0.36, color=(S[3], S[0])[j], label=f"deals {label}")
        for y_, v_ in zip(yy + (0.2 if j == 0 else -0.2), v):
            bx.text(v_ + 0.1, y_, f"{v_:.1f}", va="center", color=TEXT, fontsize=10)
    bx.set_yticks(yy, [f"{r}\n({d[r]['accept_rate'] * 100:.0f}% signed)" for r in rules])
    bx.set_xlabel("per three-player game against two sharks")
    bx.set_title("Offers that get signed", loc="left")
    bx.grid(axis="y", visible=False)
    bx.legend(loc="lower right")
    bx.set_xlim(0, max(d[r]["offers_per_game"] for r in rules) * 1.2)
    save(fig, "partner.png")


def fig_luck_split():
    """Against two sharks: the network's luck in the games it won and in the games it lost."""
    d = load("sharks_luck")
    if not d:
        return
    r = next(v for v in d["results"].values() if v["np"] == 3)
    g = np.array(r["games"], float)
    won, luck = g[:, 0] > 0, g[:, 1]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    bins = np.linspace(-1.5, 1.0, 51)
    ax.hist(luck[won], bins=bins, color=S[0], alpha=0.85, label=f"won ({won.sum()} games)")
    ax.hist(luck[~won], bins=bins, color=S[1], alpha=0.85, label=f"lost ({(~won).sum()} games)")
    ax.axvline(0, color=NEUTRAL, lw=1)
    k = luck >= 0
    ax.text(0.03, 0.97, f"luck at least zero: {k.mean() * 100:.0f}% of games, won {won[k].mean() * 100:.0f}% of them\n"
            f"luck below zero: {(~k).mean() * 100:.0f}% of games, won {won[~k].mean() * 100:.0f}% of them",
            transform=ax.transAxes, va="top", ha="left", color=TEXT, fontsize=10)
    ax.set_xlabel("the network's luck over the game (change in its chance of winning due to dice and cards)")
    ax.set_ylabel("games")
    ax.set_title(f"Three players against two sharks: what decides the games it loses ({len(g)} games)", loc="left")
    ax.legend(loc="upper right")
    save(fig, "luck_split.png")


def fig_search():
    rows = []
    for p in sorted(glob.glob(os.path.join(RES, "search_*.json"))):
        d = json.load(open(p))
        for k, r in d["results"].items():
            rows.append((k, r["sims"], r["search"]))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for k, c in (("2p", S[0]), ("4p", S[1])):
        pts = sorted((s, r) for kk, s, r in rows if kk == k)
        if not pts:
            continue
        x = [s * (1.05 if k == "4p" else 1 / 1.05) for s, _ in pts]
        y = [r.get("win_adjusted", r["win"]) for _, r in pts]
        e = [1.96 * r.get("se_adjusted", r["se"]) for _, r in pts]
        ax.errorbar(x, y, yerr=e, color=c, marker="o", ms=7, capsize=0, lw=2)
        ax.axhline(0.5 if k == "2p" else 0.25, color=c, lw=1, ls=(0, (3, 3)))
        end_label(ax, x[-1], y[-1], "head-to-head" if k == "2p" else "1 search vs 3 networks", c)
    ax.set_xscale("log", base=2)
    sims = sorted({s for _, s, _ in rows})
    ax.set_xticks(sims, [str(v) for v in sims])
    ax.minorticks_off()
    ax.set_xlim(min(sims) / 1.6, max(sims) * 1.9)
    ax.set_xlabel("simulations per move")
    ax.set_ylabel("win rate (luck-adjusted)")
    ax.set_title("Search on top of the same network")
    save(fig, "search_strength.png")


# ------------------------------------------------------------------------------------------ forecast

def fig_calibration():
    d = load("calibration")
    if not d:
        return
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    ax.plot([0, 1], [0, 1], color=NEUTRAL, lw=1, ls=(0, (3, 3)))
    for (k, r), c in zip(d["results"].items(), S):
        pts = [(b["forecast"], b["actual"], b["n"]) for b in r["bins"] if b["n"] >= 200]
        x, y, n = map(np.array, zip(*pts))
        ax.plot(x, y, color=c, lw=2, marker="o", ms=7, mec=SURFACE, mew=2,
                label=f"{k[0]} players   Brier skill {r['skill']:.2f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("forecast chance of winning")
    ax.set_ylabel("how often that player won")
    ax.set_title("The forecast is calibrated")
    gaps = ", ".join(f"{k[0]}p {r['view_gap_abs'] * 100:.1f}" for k, r in d["results"].items())
    ax.text(0.98, 0.03, f"seats agree: mean gap between one player's forecast\nfor another and that player's own, "
            f"in points: {gaps}", transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color=TEXT2)
    ax.legend(loc="upper left")
    ax.set_aspect("equal")
    save(fig, "calibration.png")


def fig_luck():
    d = load("luck")
    if not d:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw=dict(width_ratios=[1.4, 1], wspace=0.3))
    ax = axes[0]
    edges = np.linspace(-1, 1, 41)
    for (k, r), c in zip(d["results"].items(), S):
        h = np.array(r["luck_hist"], float)
        h /= h.sum()
        ax.stairs(h, edges, color=c, lw=2, label=f"{k[0]} players")
    ax.set_xlabel("a player's total luck over one game (change in chance of winning)")
    ax.set_ylabel("share of player-games")
    ax.set_title("How lucky players get")
    ax.legend()
    ax = axes[1]
    ks = list(d["results"])
    raw = [d["results"][k]["var_result"] for k in ks]
    x = np.arange(len(ks))
    other = load("luck_stage2")  # the same study with the stage-2 network as the forecaster
    series = [(d, "minus luck (final network's forecast)", S[0])]
    if other and all(k in other["results"] for k in ks):
        series.append((other, "minus luck (stage-2 network's forecast)", S[2]))
    w = 0.8 / (1 + len(series))
    ax.bar(x - 0.4 + w / 2, raw, w * 0.92, color=NEUTRAL, label="result (won or not)")
    for j, (src, label, c) in enumerate(series):
        xs = x - 0.4 + w / 2 + w * (j + 1)
        adj = [src["results"][k]["var_adjusted"] for k in ks]
        ax.bar(xs, adj, w * 0.92, color=c, label=label)
        for i, k in enumerate(ks):
            ax.text(xs[i], adj[i] + 0.004, f"{src['results'][k]['share_explained'] * 100:.0f}%\nless", ha="center",
                    va="bottom", color=TEXT, fontsize=9.5, linespacing=1.0)
    ax.set_ylim(0, 0.4)
    ax.set_yticks(np.arange(0, 0.26, 0.05))
    ax.set_xticks(x, [f"{k[0]} players" for k in ks])
    ax.set_ylabel("variance per player-game")
    ax.set_title("Variance removed by luck accounting")
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    save(fig, "luck.png")


# ------------------------------------------------------------------------------------------ economy

def fig_economy():
    rate = 0.5 * (markov.landing_per_turn(False) + markov.landing_per_turn(True))
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1.7, 1], wspace=0.22))
    ax = axes[0]
    cols = []
    for sp in B.SPACES:
        if sp.kind == B.K_STREET:
            cols.append(B.GROUPS[sp.group].color)
        elif sp.kind in (B.K_LINE, B.K_UTIL):
            cols.append("#b9c0cc")
        else:
            cols.append("#3a4560")
    ax.bar(np.arange(40), rate * 100, color=cols, width=0.82)
    ax.set_ylim(0, rate.max() * 100 * 1.32)
    ax.axhline(100 / 40 * 1.187, color=NEUTRAL, lw=1, ls=(0, (3, 3)))
    ax.text(39.6, 100 / 40 * 1.187 + 0.08, "uniform", color=TEXT2, fontsize=9, ha="right")
    ax.text(0.01, 0.97, "streets in district colours; light grey: lines and utilities; dark: everything else",
            transform=ax.transAxes, color=TEXT2, fontsize=9, va="top")
    for i in np.argsort(-rate)[:3]:
        ax.text(i, rate[i] * 100 + 0.1, B.SPACES[i].name, rotation=90, ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(np.arange(0, 40, 5))
    ax.set_xlabel("space (0 = Payday, 10 = Lockup, 20 = Plaza, 30 = Arrest)")
    ax.set_ylabel("landings per turn (%)")
    ax.set_title("Where a token stops: exact landing rates from the Markov chain")
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    rows = markov.district_table(rate)
    x = np.arange(len(rows))
    for j, (lvl, label, c) in enumerate(((0, "whole district", "#5d6b86"), (3, "three houses each", S[0]),
                                         (5, "hotels", "#8fc1f7"))):
        ax.bar(x + (j - 1) * 0.27, [r[f"payback{lvl}"] / 3 for r in rows], 0.25, color=c, label=label)
    ax.set_xticks(x, [r["group"] for r in rows], fontsize=9, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_ylabel("rounds to repay, three opponents")
    ax.set_yscale("log")
    ax.set_yticks([2, 5, 10, 20, 50, 100], ["2", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.set_title("Payback of a district")
    ax.set_ylim(2, 450)
    ax.legend(loc="upper right", fontsize=9, ncol=3, handlelength=1.2, columnspacing=1.0)
    ax.grid(axis="x", visible=False)
    save(fig, "economy.png")


# ------------------------------------------------------------------------------------------ behaviour

def fig_behavior():
    d = load("behavior_4p")
    if not d:
        return
    names = d["group_names"]
    dc = district_colors()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), gridspec_kw=dict(hspace=0.62, wspace=0.22))
    ax = axes[0, 0]
    ks = [k for k in sorted(d["buy"], key=int)]
    ax.bar(range(len(ks)), [d["buy"][k]["mean"] for k in ks], color=[dc[int(k)] for k in ks])
    ax.set_xticks(range(len(ks)), [names[int(k)] for k in ks], fontsize=9, rotation=35, ha="right",
                  rotation_mode="anchor")
    ax.set_ylim(0, 1.05)
    ax.set_title("Buys at list price when it lands on a deed")
    ax.set_ylabel("share bought")
    ax.grid(axis="x", visible=False)
    ax = axes[0, 1]
    bd = d.get("bid_pos", d["bid"])
    ks = [k for k in sorted(bd, key=int) if bd[k]["n"] >= 20]
    ax.bar(range(len(ks)), [bd[k]["mean"] for k in ks], color=[dc[int(k)] for k in ks])
    ax.axhline(1, color=TEXT, lw=1)
    ax.set_xticks(range(len(ks)), [names[int(k)] for k in ks], fontsize=9, rotation=35, ha="right",
                  rotation_mode="anchor")
    ax.set_title("Average sealed bid when it bids, as a multiple of list price")
    ax.set_ylabel("bid / list price")
    ax.grid(axis="x", visible=False)
    ax = axes[1, 0]
    lv = d["build_level"]
    ks = sorted(lv, key=int)
    tot = sum(lv.values())
    ax.bar(range(len(ks)), [lv[k] / tot for k in ks], color=S[0])
    ax.set_xticks(range(len(ks)), [("hotel" if k == "5" else f"house {k}") for k in ks])
    ax.set_title("Which building it buys")
    ax.set_ylabel("share of all builds")
    ax.grid(axis="x", visible=False)
    ax = axes[1, 1]
    ks = [k for k in sorted(d["jail_leave"], key=int) if d["jail_leave"][k]["n"] >= 30]
    ax.plot([int(k) * 10 + 5 for k in ks], [d["jail_leave"][k]["mean"] for k in ks], color=S[1], marker="o", ms=7)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("round")
    ax.set_ylabel("share paying to leave at once")
    ax.set_title("Leaving the Lockup early, by stage of the game")
    fig.suptitle(f"How the network plays: {d['games']} four-player self-play games", x=0.07, ha="left",
                 fontsize=14, fontweight="bold", y=0.99)
    save(fig, "behavior.png")


def fig_trades():
    d = load("behavior_4p")
    if not d or not d.get("trade_points"):
        return
    pts = np.array(d["trade_points"])
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.55))
    ax = axes[0]
    cand, chosen = pts[pts[:, 2] == 0], pts[pts[:, 2] == 1]
    ax.scatter(cand[:, 0], cand[:, 1], s=6, color=NEUTRAL, alpha=0.35, lw=0, label="candidate deals")
    ax.scatter(chosen[:, 0], chosen[:, 1], s=16, color=S[0], alpha=0.9, lw=0, label="deals offered")
    ax.axhline(0, color=TEXT2, lw=1)
    ax.axvline(0, color=TEXT2, lw=1)
    lim = np.quantile(np.abs(pts[:, :2]), 0.995)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.text(lim * 0.95, lim * 0.92, "both gain: the losers are\nthe players not in the deal", ha="right", va="top",
            color=TEXT, fontsize=10)
    ax.set_xlabel("proposer's forecast gain (chance of winning)")
    ax.set_ylabel("partner's forecast gain")
    ax.set_title("Pricing deals with the forecast")
    ax.legend(loc="lower left", markerscale=2)
    ax = axes[1]
    k = d.get("deal_kinds")
    if k:
        labels = ["completes a district\nfor the proposer", "completes a district\nfor the partner",
                  "completes one\nfor both", "completes none"]
        vals = [k["proposer"], k["partner"], k["both"], k["neither"]]
        tot = max(1, sum(vals))
        y = np.arange(4)[::-1]
        ax.barh(y, [v / tot for v in vals], color=[S[0], S[2], S[3], NEUTRAL], height=0.62)
        for yy, v in zip(y, vals):
            ax.text(v / tot + 0.01, yy, f"{v / tot * 100:.0f}%", va="center", color=TEXT, fontsize=10)
        ax.set_yticks(y, labels)
        ax.set_xlim(0, max(v / tot for v in vals) * 1.25)
        ax.set_xlabel("share of accepted deals")
        ax.set_title(f"What the {tot} accepted deals did")
        ax.grid(axis="y", visible=False)
    save(fig, "trades.png")


def fig_game():
    """The forecast over the game in the video, with the moments that moved it most."""
    path = os.path.join(MEDIA, "selfplay.json")
    if not os.path.exists(path):
        return
    d = json.load(open(path))
    fr = d["frames"]
    names = d["names"]
    n = len(names)
    cols = ["#ff5d8f", "#3db8ff", "#ffc43d", "#34d38c"]  # the players' colours in the video
    x = np.arange(len(fr))
    win = np.array([f["win"] for f in fr])
    luck = np.array([f["luck"] for f in fr])
    fig = plt.figure(figsize=(13, 8.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.2, 1, 0.7], hspace=0.16)
    ax = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax)
    for p in range(n):
        ax.plot(x, win[:, p], color=cols[p], lw=1.8, label=names[p])
        ax2.plot(x, luck[:, p], color=cols[p], lw=1.5)
    # the largest single-event swings, numbered on the chart and listed underneath
    jumps = np.abs(np.diff(win, axis=0)).max(1)
    picked = []
    for i in np.argsort(-jumps):
        if len(picked) == 5:
            break
        if all(abs(i - j) > len(fr) * 0.05 for j in picked) and fr[i + 1]["kind"] != "over":
            picked.append(int(i))
    lines = []
    for k, i in enumerate(sorted(picked)):
        f = fr[i + 1]
        p = int(np.argmax(np.abs(win[i + 1] - win[i])))
        ax.plot([i + 1], [win[i + 1, p]], "o", ms=15, color=SURFACE, mec=TEXT, mew=1.2, zorder=5)
        ax.text(i + 1, win[i + 1, p], str(k + 1), ha="center", va="center", fontsize=9, color=TEXT,
                fontweight="bold", zorder=6)
        delta = win[i + 1, p] - win[i, p]
        lines.append(f"{k + 1}   round {f['round']}: {f['caption']}   ({names[p]} {delta * 100:+.0f} points)")
    ax.set_ylim(0, 1.04)
    ax.set_ylabel("forecast chance of winning")
    ax.set_title(f"One game, as the network saw it: {names[d['winner']]} wins")
    ax.legend(loc="upper left", ncol=n, handlelength=1.6)
    plt.setp(ax.get_xticklabels(), visible=False)
    ax2.axhline(0, color=TEXT2, lw=1)
    ax2.set_ylabel("luck so far")
    rounds = [f["round"] for f in fr]
    ticks = [i for i in range(len(fr)) if i == 0 or rounds[i] != rounds[i - 1] and rounds[i] % 5 == 0]
    ax2.set_xticks(ticks, [str(rounds[i]) for i in ticks])
    ax2.set_xlabel("round")
    tx = fig.add_subplot(gs[2])
    tx.axis("off")
    for k, ln in enumerate(lines):
        tx.text(0.0, 0.62 - k * 0.17, ln, transform=tx.transAxes, fontsize=9.5, color=TEXT2, va="top")
    save(fig, "game.png")


def main():
    for f in (fig_training, fig_strength, fig_steps, fig_partner, fig_luck_split, fig_search, fig_calibration,
              fig_luck, fig_economy, fig_behavior, fig_trades, fig_game):
        f()


if __name__ == "__main__":
    main()
