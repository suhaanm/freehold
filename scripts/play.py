"""Play Freehold in the terminal against the trained network.

    .venv/bin/python scripts/play.py                      # you and three networks
    .venv/bin/python scripts/play.py --players 2 --hints  # head-to-head, with the network's advice
    .venv/bin/python scripts/play.py --opponents bot:shark,bot:eager --board board.png

Every decision lists your legal moves by number. --hints shows the network's forecast of everyone's
chance of winning and the move it would make in your place. --board writes a picture of the board to a
PNG after every event, so you can keep it open in an image viewer while you play.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from freehold import board as B  # noqa: E402
from freehold import engine as E  # noqa: E402
from freehold import luck as L  # noqa: E402
from freehold.agent import TradeConfig  # noqa: E402
from freehold.record import NAMES, Record, deeds, event_frames, money  # noqa: E402
from freehold.tournament import Player, decide, load_controller  # noqa: E402

HUMAN = 15  # controller id of the human seat


def action_name(a: int, s: dict, me: int) -> str:
    if a == E.A_END:
        return "end the turn" + (" (and roll again)" if s["phase"] == "manage" and s["doubles"] else "")
    if a == E.A_ROLL_JAIL:
        return "roll for doubles"
    if a == E.A_PAY_JAIL:
        return f"pay {B.JAIL_FINE} and roll"
    if a == E.A_PASS_JAIL:
        return "use your pass and roll"
    pos = int(s["pos"][me])
    if a == E.A_BUY:
        return f"buy {B.SPACES[pos].name} for {money(B.SPACES[pos].price)}"
    if a == E.A_DECLINE:
        return f"decline {B.SPACES[pos].name}: it goes to auction"
    if E.A_BID <= a < E.A_BUILD:
        lvl = a - E.A_BID
        amt = E.bid_amount(s["auc_prop"], lvl)
        return "no bid" if lvl == 0 else f"bid {money(amt)}"
    if E.A_BUILD <= a < E.A_SELL:
        x = B.STREETS[a - E.A_BUILD]
        h = int(s["houses"][x])
        return f"build {'a hotel' if h == 4 else f'house {h + 1}'} on {B.SPACES[x].name} for {B.SPACES[x].house_cost}"
    if E.A_SELL <= a < E.A_MORT:
        x = B.STREETS[a - E.A_SELL]
        return f"sell a building on {B.SPACES[x].name} for {B.SPACES[x].house_cost // 2}"
    if E.A_MORT <= a < E.A_UNMORT:
        x = B.PROPERTIES[a - E.A_MORT]
        return f"mortgage {B.SPACES[x].name} for {B.SPACES[x].price // 2}"
    x = B.PROPERTIES[a - E.A_UNMORT]
    m = B.SPACES[x].price // 2
    return f"pay off {B.SPACES[x].name} for {m + (m + 9) // 10}"


def holdings(s: dict, p: int) -> str:
    out = []
    for g in range(B.N_GROUPS + 2):
        mine = [x for x in B.GROUP_MEMBERS[g] if s["owner"][x] == p]
        if not mine:
            continue
        name = B.GROUPS[g].name if g < B.N_GROUPS else ("Lines" if g == B.G_LINE else "Utilities")
        items = []
        for x in mine:
            t = B.SPACES[x].name
            h = int(s["houses"][x])
            if h:
                t += " [hotel]" if h == 5 else f" [{h}h]"
            if s["mortgaged"][x]:
                t += " (mortgaged)"
            items.append(t)
        full = "*" if len(mine) == len(B.GROUP_MEMBERS[g]) else ""
        out.append(f"{name}{full}: " + ", ".join(items))
    return "; ".join(out) or "no deeds"


def show_table(s: dict, names: list, win=None):
    print()
    for p in range(s["np"]):
        if not s["alive"][p]:
            print(f"  {names[p]:6s} bankrupt")
            continue
        where = "in the Lockup" if s["in_jail"][p] else B.SPACES[s["pos"][p]].name
        w = f"  win {win[p] * 100:4.1f}%" if win is not None else ""
        print(f"  {names[p]:6s} cash {money(int(s['cash'][p])):>6s}  worth {money(int(s['worth'][p])):>6s}  "
              f"on {where}{w}")
        print(f"         {holdings(s, p)}")
    print(f"  bank: {s['bank_houses']} houses, {s['bank_hotels']} hotels left; round {s['round'] + 1}")


def ask(prompt: str, n: int, default: int = 0) -> int:
    while True:
        try:
            r = input(prompt).strip()
        except EOFError:
            sys.exit(0)
        if r == "" and default >= 0:
            return default
        if r in ("q", "quit"):
            sys.exit(0)
        if r.isdigit() and 0 <= int(r) < n:
            return int(r)
        print(f"  enter a number from 0 to {n - 1} (q to quit)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(ROOT, "weights", "freehold.safetensors"))
    ap.add_argument("--players", type=int, default=4)
    ap.add_argument("--opponents", default="", help="comma-separated specs, e.g. bot:shark,net:path")
    ap.add_argument("--seat", type=int, default=0, help="your seat; 0 is the first listed (play order is random)")
    ap.add_argument("--name", default="Guest")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hints", action="store_true", help="show the network's forecast and advice")
    ap.add_argument("--board", default="", help="write the board to this PNG after every event")
    ap.add_argument("--auto", action="store_true", help="let the network play your seat too (demo)")
    a = ap.parse_args()

    opp = a.opponents.split(",") if a.opponents else [f"net:{a.weights}"] * (a.players - 1)
    n = len(opp) + 1
    specs = opp[:a.seat] + ["human"] + opp[a.seat:]
    names = [NAMES[i] if i != a.seat else a.name for i in range(n)]
    players = {i: Player(s) for i, s in enumerate(specs) if s != "human"}
    uniq: dict[str, int] = {}
    for p in players.values():
        if p.kind != "bot" and p.spec not in uniq:
            uniq[p.spec] = len(uniq)
    by_ctrl = {uniq[p.spec]: p for p in players.values() if p.kind != "bot"}
    ctrls = [HUMAN if s == "human" else (E.bot_ctrl(players[i].bot) if players[i].kind == "bot" else uniq[s])
             for i, s in enumerate(specs)] + [0] * (E.MAXP - n)
    advisor = load_controller(a.weights)
    rng = np.random.default_rng(a.seed)
    v = E.VecEnv(1, 1)
    L.enable_log(v, True)
    v.reset(np.array([0]), [n], np.array([ctrls]), np.array([a.seed + 1], np.uint64), 200, True)
    rec = Record(np=n, names=names, specs=specs)
    print(f"Freehold: {', '.join(f'{names[i]} ({specs[i]})' for i in range(n))}")
    log = []
    trade_cfg = TradeConfig()
    while True:
        gl, cl = L.take_log(v, 0)
        events = [("chance", g, int(c)) for g, c in zip(gl, cl)]
        k0 = len(rec.frames)
        for ev in events:
            event_frames(rec, ev, rng)
        for f in rec.frames[k0:]:
            print("  " + f.caption)
            log.append(f.caption)
        info = v.info()
        state = v.get_bytes(0)
        s = E.parse_snapshot(E.Game.from_bytes(state).snapshot())
        if a.board:
            from freehold.render import render
            render(s, names, log[-8:], round_label=f"Round {s['round'] + 1}").save(a.board)
        if info[0, 0] == E.DK_OVER:
            w = s["winner"]
            show_table(s, names)
            print(f"\n{names[w]} wins{' on net worth at the round limit' if s['by_cap'] else ''}.")
            return
        live = np.array([0])
        kind, owner = int(info[0, 0]), int(info[0, 3])
        if owner != HUMAN or a.auto:
            if owner == HUMAN:
                sub = info.copy()
                sub[0, 3] = 0
                acts = decide(v, sub, live, {0: Player(f"net:{a.weights}")}, rng, trade_cfg)
            else:
                acts = decide(v, info, live, by_ctrl, rng, trade_cfg)
            extra = None
            if kind == E.DK_TRADE:
                _, _, _, desc = v.trade_obs(live)
                extra = dict(desc=desc.copy(), details=None)
            k0 = len(rec.frames)
            event_frames(rec, ("decision", state, kind, int(acts[0]), extra), rng)
            for f in rec.frames[k0:]:
                print("  " + f.caption)
                log.append(f.caption)
            v.step(live, acts)
            continue
        me = int(info[0, 2]) if kind == E.DK_POLICY else a.seat
        win = None
        if a.hints:
            o, d = E.Game.from_bytes(state).value_obs()
            rel = advisor.win(o[None])[0]
            win = np.zeros(E.MAXP)
            for r in range(n):
                win[(d + r) % n] = rel[r]
        show_table(s, names, win)
        extra = None
        if kind == E.DK_POLICY:
            obs, mask = v.obs(live)
            legal = np.flatnonzero(mask[0])
            hint = ""
            if a.hints:
                best = int(advisor.act(obs, mask, rng, greedy=True)[0][0])
                hint = f"  (the network would: {action_name(best, s, me)})"
            print(f"\n{a.name}, phase: {s['phase']}{hint}")
            if s["phase"] == "auction":
                print(f"  sealed auction for {B.SPACES[s['auc_prop']].name} (list {B.SPACES[s['auc_prop']].price});"
                      " the winner pays the second-highest bid")
            if s["phase"] == "raise":
                print(f"  you owe {money(s['debt'])} and must raise cash")
            for i, x in enumerate(legal):
                print(f"  [{i}] {action_name(int(x), s, me)}")
            act = int(legal[ask("> ", len(legal))])
        elif kind == E.DK_TRADE:
            counts, offsets, obs, desc = v.trade_obs(live)
            print(f"\n{a.name}, you may propose one deal:")
            print("  [0] no deal")
            for i, row in enumerate(desc):
                give = [B.SPACES[x].name for x in deeds(int(row[5]))] + ([money(int(row[2]))] if row[2] > 0 else [])
                get = [B.SPACES[x].name for x in deeds(int(row[6]))] + ([money(-int(row[2]))] if row[2] < 0 else [])
                print(f"  [{i + 1}] to {names[int(row[0])]}: give {' + '.join(give) or 'nothing'}, "
                      f"get {' + '.join(get) or 'nothing'}")
            act = ask("> ", len(desc) + 1) - 1
            extra = dict(desc=desc.copy(), details=None)
        else:
            off = s["offer"]
            give = [B.SPACES[x].name for x in deeds(off["give"])] + ([money(off["cash"])] if off["cash"] > 0 else [])
            get = [B.SPACES[x].name for x in deeds(off["get"])] + ([money(-off["cash"])] if off["cash"] < 0 else [])
            print(f"\n{names[off['proposer']]} offers you {' + '.join(give) or 'nothing'} "
                  f"for your {' + '.join(get) or 'nothing'}")
            if a.hints:
                w2 = advisor.win(v.respond_obs(live))
                print(f"  (the network forecasts your chance {w2[0, 0] * 100:.1f}% -> {w2[1, 0] * 100:.1f}%)")
            act = ask("  [0] decline  [1] accept > ", 2)
        k0 = len(rec.frames)
        event_frames(rec, ("decision", state, kind, act, extra), rng)
        for f in rec.frames[k0:]:
            print("  " + f.caption)
            log.append(f.caption)
        v.step(live, np.array([act], np.int32))


if __name__ == "__main__":
    main()
