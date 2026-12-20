"""Record one game move by move, with captions, forecasts and luck, for replays and videos.

The game runs in the vectorized engine exactly as in evaluation. The chance log recovers every roll and card
drawn between decisions, so the record holds each state the board passed through.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import board as B
from . import engine as E
from . import luck as L
from .agent import TradeConfig, choose_trades
from .tournament import Player, decide, load_controller

ROLL_SUM = [2, 3, 4, 4, 5, 6, 6, 7, 8, 8, 9, 10, 10, 11, 12]
ROLL_DBL = [1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]
NAMES = ["Rose", "Sky", "Sun", "Mint"]
DECK_NAMES = ["Fortune", "Civic"]


def deeds(mask: int) -> list[int]:
    return [B.PROPERTIES[i] for i in range(len(B.PROPERTIES)) if (mask >> i) & 1]


def money(x: int) -> str:
    return f"{x:,}"


@dataclass
class Frame:
    state: np.ndarray             # raw game bytes after the event
    caption: str
    kind: str                     # roll, jail_roll, card, buy, auction, build, sell, mortgage, unmortgage, ...
    actor: int
    dice: tuple | None = None
    card: tuple | None = None     # (deck, index)
    focus: int = -1               # space to highlight
    win: np.ndarray = None
    luck: np.ndarray = None       # cumulative luck per seat after this frame
    trade: dict | None = None


@dataclass
class Record:
    np: int
    names: list
    specs: list
    frames: list = field(default_factory=list)
    winner: int = -1
    seed: int = 0


def _snap(gb: np.ndarray) -> dict:
    return E.parse_snapshot(E.Game.from_bytes(gb).snapshot())


def _dice(total: int, dbl: bool, rng: np.random.Generator) -> tuple[int, int]:
    if dbl:
        return total // 2, total // 2
    pairs = [(a, total - a) for a in range(1, 7) if 1 <= total - a <= 6 and a != total - a]
    return pairs[rng.integers(len(pairs))]


def _landing(before: dict, after: dict, p: int, names: list) -> str:
    """What happened to player p between two snapshots: rent, duty, salary, purchase offers, arrests."""
    bits = []
    if not after["alive"][p] and before["alive"][p]:
        return "goes bankrupt"
    pos = after["pos"][p]
    sp = B.SPACES[pos]
    if after["in_jail"][p] and not before["in_jail"][p]:
        return "is sent to the Lockup"
    if pos < before["pos"][p] and not after["in_jail"][p] and after["cash"][p] - before["cash"][p] >= 0 \
            and sp.kind != B.K_START:
        bits.append(f"collects {B.SALARY} at Payday")
    owner = after["owner"][pos]
    if sp.kind in (B.K_STREET, B.K_LINE, B.K_UTIL):
        if owner >= 0 and owner != p:
            paid = after["cash"][owner] - before["cash"][owner]
            if paid > 0:
                bits.append(f"pays {names[owner]} {money(paid)} rent")
            elif after["mortgaged"][pos]:
                bits.append("mortgaged, so no rent")
        elif owner < 0 and after["phase"] == "buy":
            bits.append(f"can buy it for {money(sp.price)}")
        elif owner < 0 and after["phase"] == "auction":
            bits.append("cannot afford it: auction")
    elif sp.kind == B.K_TAX:
        bits.append(f"pays {money(sp.tax)} duty")
    if after["phase"] == "raise" and after["debtor"] == p:
        bits.append(f"owes {money(after['debt'])} and must raise cash")
    return ", ".join(bits)


def record_game(specs: list[str], seed: int = 0, round_cap: int = 200, forecaster: str | None = None,
                trade_cfg: TradeConfig | None = None, names: list | None = None, max_frames: int = 100000) -> Record:
    """Play one game (one spec per seat, seat order as given) and return its frames."""
    n = len(specs)
    names = names or NAMES[:n]
    trade_cfg = trade_cfg or TradeConfig()
    players = [Player(s) for s in specs]
    uniq: dict[str, int] = {}
    for p in players:
        if p.kind != "bot" and p.spec not in uniq:
            uniq[p.spec] = len(uniq)
    by_ctrl = {uniq[p.spec]: p for p in players if p.kind != "bot"}
    ctrls = [E.bot_ctrl(p.bot) if p.kind == "bot" else uniq[p.spec] for p in players] + [0] * (E.MAXP - n)
    rng = np.random.default_rng(seed)
    v = E.VecEnv(1, 1)
    L.enable_log(v, True)
    v.reset(np.array([0]), [n], np.array([ctrls]), np.array([seed + 1], np.uint64), round_cap, True)
    rec = Record(np=n, names=names, specs=list(specs), seed=seed)
    events = []  # ("chance", before_bytes, code) | ("decision", before_bytes, kind, choice, extra)
    for _ in range(max_frames):
        info = v.info()
        gl, cl = L.take_log(v, 0)
        events += [("chance", g, int(c)) for g, c in zip(gl, cl)]
        if info[0, 0] == E.DK_OVER:
            break
        state = v.get_bytes(0)
        live = np.array([0])
        extra = None
        if info[0, 0] == E.DK_TRADE:
            ctl = by_ctrl[int(info[0, 3])].ctl
            counts, offsets, obs, desc = v.trade_obs(live)
            w = ctl.win(obs)
            details = []
            ch = choose_trades(w, counts, offsets, desc, trade_cfg, None, details)
            acts = ch
            extra = dict(desc=desc.copy(), details=details[0] if details else None)
        else:
            acts = decide(v, info, live, by_ctrl, rng, trade_cfg)
        events.append(("decision", state, int(info[0, 0]), int(acts[0]), extra))
        v.step(live, acts)
    final = v.get_bytes(0)
    rec.winner = int(v.info()[0, 4])
    _build_frames(rec, events, final, rng)
    if forecaster:
        _forecast(rec, forecaster, v, events)
    return rec


def _build_frames(rec: Record, events: list, final: np.ndarray, rng):
    for ev in events:
        event_frames(rec, ev, rng)
    fin = _snap(final)
    w = fin["winner"]
    how = "on net worth at the round limit" if fin["by_cap"] else "as the last player standing"
    rec.frames.append(Frame(final, f"{rec.names[w]} wins {how}", "over", w))


def event_frames(rec: Record, ev: tuple, rng):
    """Append the frames (zero or one) that one logged event produces."""
    names = rec.names
    if ev[0] == "chance":
        _, gb, code = ev
        g = E.Game.from_bytes(gb)
        before = _snap(gb)
        ph = before["phase"]
        p = int(before["cur"])
        g.apply_outcome(code)
        after_b = g.get_bytes()
        after = _snap(after_b)
        if ph in ("roll", "jail_roll"):
            total, dbl = ROLL_SUM[code], bool(ROLL_DBL[code])
            d = _dice(total, dbl, rng)
            pos = after["pos"][p]
            if ph == "roll":
                if dbl and before["doubles"] == 2 and after["in_jail"][p]:
                    cap = f"{names[p]} rolls a third double and goes to the Lockup"
                elif after["in_jail"][p] and (before["pos"][p] + total) % B.N_SPACES == B.GO_TO_JAIL_POS:
                    cap = f"{names[p]} rolls {d[0]}+{d[1]}: Arrest! Off to the Lockup"
                else:
                    what = _landing(before, after, p, names)
                    cap = f"{names[p]} rolls {d[0]}+{d[1]}{' (double)' if dbl else ''}: {B.SPACES[pos].name}" + \
                          (f", {what}" if what else "")
            else:
                if dbl:
                    cap = f"{names[p]} rolls a double in the Lockup and walks out to {B.SPACES[pos].name}"
                elif not after["in_jail"][p]:
                    cap = f"{names[p]} misses a third time, pays {B.JAIL_FINE} and moves to {B.SPACES[pos].name}"
                else:
                    cap = f"{names[p]} rolls {d[0]}+{d[1]} and stays in the Lockup"
            rec.frames.append(Frame(after_b, cap, ph, p, dice=d, focus=int(pos)))
        else:
            deck = before["card_deck"]
            card = B.DECKS[deck][code]
            pos = after["pos"][p]
            what = _landing(before, after, p, names) if card.kind in (B.C_MOVE_TO, B.C_MOVE_BY, B.C_NEAREST_LINE,
                                                                       B.C_NEAREST_UTIL) else ""
            cap = f"{names[p]} draws {DECK_NAMES[deck]}: “{card.text}”" + (f" {what}." if what else "")
            rec.frames.append(Frame(after_b, cap, "card", p, card=(deck, code), focus=int(pos)))
        return
    _, gb, kind, a, extra = ev
    g = E.Game.from_bytes(gb)
    before = _snap(gb)
    p = g.decider
    if kind == E.DK_TRADE:
        if a < 0:
            return
        row = extra["desc"][a]
        q, cash, give, get = int(row[0]), int(row[2]), deeds(int(row[5])), deeds(int(row[6]))
        g.trade_choice(a)
        parts_give = [B.SPACES[x].name for x in give] + ([f"{money(cash)}"] if cash > 0 else [])
        parts_get = [B.SPACES[x].name for x in get] + ([f"{money(-cash)}"] if cash < 0 else [])
        cap = f"{names[p]} offers {names[q]}: {' + '.join(parts_give) or 'nothing'} for " \
              f"{' + '.join(parts_get) or 'nothing'}"
        det = extra.get("details")
        tr = dict(proposer=p, partner=q, give=give, get=get, cash=cash)
        if det is not None:
            tr["gain_me"] = float(det["g_me"][a])
            tr["gain_partner"] = float(det["g_partner"][a])
        rec.frames.append(Frame(g.get_bytes(), cap, "offer", p, focus=(get or give)[0], trade=tr))
        return
    if kind == E.DK_RESPOND:
        g.trade_choice(a)
        prop = rec.frames[-1].trade["proposer"] if rec.frames and rec.frames[-1].trade else -1
        cap = f"{names[p]} {'accepts' if a else 'declines'} {names[prop] if prop >= 0 else 'the'} offer"
        rec.frames.append(Frame(g.get_bytes(), cap, "accept" if a else "decline", p))
        return
    g.apply(a)
    after_b = g.get_bytes()
    after = _snap(after_b)
    pos = before["pos"][p]
    sp = B.SPACES[pos]
    if a == E.A_END or a == E.A_ROLL_JAIL:
        return
    if a == E.A_PAY_JAIL:
        cap, k = f"{names[p]} pays {B.JAIL_FINE} to leave the Lockup", "jail"
    elif a == E.A_PASS_JAIL:
        cap, k = f"{names[p]} uses a pass to leave the Lockup", "jail"
    elif a == E.A_BUY:
        cap, k = f"{names[p]} buys {sp.name} for {money(sp.price)}", "buy"
    elif a == E.A_DECLINE:
        cap, k = f"{names[p]} passes on {sp.name}: it goes to auction", "decline"
    elif E.A_BID <= a < E.A_BUILD:
        if after["phase"] == "auction":
            return  # sealed bids are revealed when the auction closes
        prop = before["auc_prop"]
        w = after["owner"][prop]
        if w >= 0:
            paid = before["cash"][w] - after["cash"][w]
            cap = f"{names[w]} wins {B.SPACES[prop].name} at auction for {money(paid)}"
        else:
            cap = f"Nobody bids for {B.SPACES[prop].name}"
        rec.frames.append(Frame(after_b, cap, "auction", p, focus=int(prop)))
        return
    elif E.A_BUILD <= a < E.A_SELL:
        x = B.STREETS[a - E.A_BUILD]
        h = int(after["houses"][x])
        size = "a hotel" if h == 5 else f"{h} house" + ("s" if h > 1 else "")
        cap, k = f"{names[p]} builds on {B.SPACES[x].name}: {size}", "build"
        rec.frames.append(Frame(after_b, cap, k, p, focus=x))
        return
    elif E.A_SELL <= a < E.A_MORT:
        x = B.STREETS[a - E.A_SELL]
        cap, k = f"{names[p]} sells a building on {B.SPACES[x].name}", "sell"
        rec.frames.append(Frame(after_b, cap, k, p, focus=x))
        return
    elif E.A_MORT <= a < E.A_UNMORT:
        x = B.PROPERTIES[a - E.A_MORT]
        cap, k = f"{names[p]} mortgages {B.SPACES[x].name} for {money(B.SPACES[x].price // 2)}", "mortgage"
        rec.frames.append(Frame(after_b, cap, k, p, focus=x))
        return
    else:
        x = B.PROPERTIES[a - E.A_UNMORT]
        cap, k = f"{names[p]} pays off the mortgage on {B.SPACES[x].name}", "unmortgage"
        rec.frames.append(Frame(after_b, cap, k, p, focus=x))
        return
    rec.frames.append(Frame(after_b, cap, k, p, focus=int(pos)))


def _forecast(rec: Record, forecaster: str, v: E.VecEnv, events: list):
    ctl = load_controller(forecaster)
    states = np.stack([f.state for f in rec.frames])
    win = L.state_values(ctl, v, states, rec.np)
    ch = [e for e in events if e[0] == "chance"]
    if ch:
        lk = L.event_luck(ctl, v, np.stack([e[1] for e in ch]), np.array([e[2] for e in ch]), rec.np)[0]
    cum = np.zeros(E.MAXP, np.float32)
    k = 0
    for i, f in enumerate(rec.frames):
        f.win = win[i]
        if f.kind in ("roll", "jail_roll", "card"):
            cum = cum + lk[k]
            k += 1
        f.luck = cum.copy()
