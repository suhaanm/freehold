"""SVG diagrams for the write-up: network, training pipeline, a turn, the search tree, luck accounting.

    .venv/bin/python scripts/make_diagrams.py
"""
from __future__ import annotations

import os
import sys
from xml.sax.saxutils import escape

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from freehold.render import font  # noqa: E402  (text metrics for layout)

MEDIA = os.path.join(ROOT, "media")
BG = "#111a2d"
CARD = "#18233b"
EDGE = "#2c3a5a"
TEXT = "#e8e6e1"
TEXT2 = "#9aa3b5"
BLUE, ORANGE, AQUA, YELLOW = "#338ced", "#e76624", "#00a888", "#d28e05"
GOLD = "#d6b262"
FONT = "Avenir Next, Avenir, Helvetica Neue, Helvetica, Arial, sans-serif"
MONO = "Menlo, SFMono-Regular, Consolas, monospace"


class Svg:
    def __init__(self, w, h, title):
        self.w, self.h = w, h
        self.items = [f'<rect width="{w}" height="{h}" rx="14" fill="{BG}"/>']
        self.title = title
        self.defs = (f'<marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                     f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{TEXT2}"/></marker>')

    def text(self, x, y, s, size=14, color=TEXT, anchor="start", weight=400, family=FONT, italic=False):
        st = ' font-style="italic"' if italic else ""
        self.items.append(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}" fill="{color}" '
                          f'text-anchor="{anchor}" font-weight="{weight}"{st}>{escape(s)}</text>')

    def box(self, x, y, w, h, fill=CARD, stroke=EDGE, rx=10, sw=1.5, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.items.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" '
                          f'stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def label_box(self, x, y, w, h, title, lines=(), accent=BLUE, fill=CARD, tsize=15, lsize=12.5):
        self.box(x, y, w, h, fill=fill)
        self.items.append(f'<rect x="{x:.1f}" y="{y + 10:.1f}" width="4" height="{h - 20:.1f}" rx="2" fill="{accent}"/>')
        self.text(x + 16, y + 24, title, tsize, TEXT, weight=600)
        for k, ln in enumerate(lines):
            self.text(x + 16, y + 44 + k * (lsize + 5), ln, lsize, TEXT2)

    def line(self, pts, color=TEXT2, w=1.6, arrow=True, dash=None):
        p = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        m = ' marker-end="url(#arr)"' if arrow else ""
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.items.append(f'<polyline points="{p}" fill="none" stroke="{color}" stroke-width="{w}"{m}{d} '
                          f'stroke-linejoin="round"/>')

    def circle(self, x, y, r, fill, stroke=None, sw=2):
        s = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        self.items.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}"{s}/>')

    def diamond(self, x, y, r, fill, stroke=None):
        s = f' stroke="{stroke}" stroke-width="2"' if stroke else ""
        self.items.append(f'<polygon points="{x},{y - r} {x + r},{y} {x},{y + r} {x - r},{y}" fill="{fill}"{s}/>')

    def save(self, name):
        os.makedirs(MEDIA, exist_ok=True)
        body = "\n".join(self.items)
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" '
               f'height="{self.h}" role="img" aria-label="{escape(self.title)}"><title>{escape(self.title)}</title>'
               f'<defs>{self.defs}</defs>\n{body}\n</svg>\n')
        with open(os.path.join(MEDIA, name), "w") as f:
            f.write(svg)
        print("wrote", os.path.join(MEDIA, name))


def tw(s, size=14, kind="ui"):
    return font(kind, int(size)).getlength(s)


# ------------------------------------------------------------------------------------------ network

def network():
    g = Svg(1180, 560, "Freehold network: one transformer over game, player and space tokens, three heads")
    g.text(32, 44, "The network", 22, weight=700)
    g.text(32, 68, "388,972 parameters. One transformer over 45 tokens; every output is read off the token it is about.",
           13.5, TEXT2)
    # tokens
    y0 = 110
    g.label_box(32, y0, 300, 70, "1 game token", ["round, phase, bank houses, decks,", "auction and debt in progress"],
                GOLD)
    g.label_box(32, y0 + 86, 300, 88, "4 player tokens", ["seats relative to the one deciding:", "cash, position, Lockup,",
                                                         "worth, what each could raise"], AQUA)
    g.label_box(32, y0 + 190, 300, 104, "40 space tokens", ["owner (relative), buildings, mortgage,",
                                                         "district progress, rent now and next,",
                                                         "+ fixed table: price, rents, landing rate"], BLUE)
    g.text(32, y0 + 320, "empty seats are masked out of attention", 12, TEXT2, italic=True)
    # trunk
    tx, ty, tw_, th = 400, 140, 330, 260
    g.box(tx, ty, tw_, th, fill="#1c2a47")
    g.text(tx + tw_ / 2, ty + 34, "transformer", 17, anchor="middle", weight=600)
    g.text(tx + tw_ / 2, ty + 56, "4 blocks, width 96, 4 heads", 13, TEXT2, anchor="middle")
    for k in range(4):
        by = ty + 76 + k * 42
        g.box(tx + 30, by, tw_ - 60, 32, fill=CARD, rx=7)
        g.text(tx + tw_ / 2, by + 21, "attention + MLP", 12.5, TEXT2, anchor="middle")
    g.text(tx + tw_ / 2, ty + th + 26, "learned bias per head for every token pair:", 12, TEXT2, anchor="middle",
           italic=True)
    g.text(tx + tw_ / 2, ty + th + 44, "board geometry it can learn (dice reach, districts)", 12, TEXT2,
           anchor="middle", italic=True)
    for yy in (y0 + 35, y0 + 130, y0 + 242):
        g.line([(338, yy), (370, yy), (370, ty + th / 2), (tx - 6, ty + th / 2)])
    # heads
    hx = 800
    g.label_box(hx, 92, 350, 104, "space head  (per space)", ["4 logits on each space's token: build,",
                                                              "sell (22 streets), mortgage, pay off",
                                                              "(28 deeds) = 100 actions"], BLUE)
    g.label_box(hx, 214, 350, 104, "global head  (game token + pool)", ["end turn, Lockup choices, buy,",
                                                                        "decline, 17 sealed-bid levels", "= 23 actions"],
                GOLD)
    g.label_box(hx, 336, 350, 120, "value head  (per player token)", ["one logit per seat, softmax over the",
                                                                      "seats still alive = each player's",
                                                                      "chance of winning; also prices trades"], AQUA)
    for yy in (144, 266, 396):
        g.line([(tx + tw_ + 6, ty + th / 2), (770, ty + th / 2), (770, yy), (hx - 6, yy)])
    g.text(hx, 490, "policy = softmax over the 123 actions, illegal ones masked", 12.5, TEXT2)
    g.text(hx, 510, "(trades are not policy actions: the value head scores them)", 12.5, TEXT2)
    g.save("network.svg")


# ------------------------------------------------------------------------------------------ pipeline

def pipeline():
    g = Svg(1180, 470, "Training pipeline: engine, PPO self-play, search-guided self-play, then fine-tuning against bots")
    g.text(32, 44, "Training", 22, weight=700)
    g.text(32, 68, "One network for 2, 3 and 4 players, trained from nothing in about seven hours on one laptop.", 13.5,
           TEXT2)
    w, gap, y = 250, 36, 100
    xs = [32 + k * (w + gap) for k in range(4)]
    g.label_box(xs[0], y, w, 150, "C++ engine", ["rules as a state machine, exact", "dice and card odds, deal",
                                                 "candidates, bots, tree search", "~3,000 bot games/s per core"], GOLD)
    g.label_box(xs[1], y, w, 150, "Stage 1: PPO self-play", ["4.5 h, 768 games at a time", "60% self, 25% past selves,",
                                                             "15% bots; reward: winning", "critic: the network's forecast"],
                BLUE)
    g.label_box(xs[2], y, w, 150, "Stage 2: search-guided", ["1.75 h; every move by Gumbel", "search; policy learns its",
                                                             "choice, the forecast its values", "and the eventual winner"],
                ORANGE)
    g.label_box(xs[3], y, w, 150, "Stage 3: against the bots", ["0.9 h; 70% of tables against bots", "it is told about, mostly sharks;",
                                                                "30% self and past selves", "keep it general"],
                AQUA)
    for k in range(3):
        g.line([(xs[k] + w + 2, y + 75), (xs[k + 1] - 6, y + 75)])
    g.label_box(32, 290, 330, 150, "Deals by forecast", ["engine lists deals that complete or", "advance a district; the network",
                                                         "offers the one its forecast likes", "best; to a bot, the best bet under",
                                                         "a learned model of what it signs"],
                AQUA)
    g.label_box(424, 290, 330, 150, "Forecast from every seat", ["each position is also scored as a",
                                                                 "random other player sees it, so", "the forecast agrees whoever",
                                                                 "is looking (search needs that)"], AQUA)
    g.label_box(816, 290, 330, 150, "Evaluation", ["scripted bots at every table size,", "head-to-head between stages,",
                                                   "luck-adjusted win rates", "calibration of the forecast"], YELLOW)
    g.line([(xs[0] + w / 2, 250), (xs[0] + w / 2, 284)], dash="4 4")  # the engine lists the deals
    g.line([(xs[1] + w / 2, 250), (xs[1] + w / 2, 284)], dash="4 4")  # stage 1 trains every seat's view
    g.save("pipeline.svg")


# ------------------------------------------------------------------------------------------ a turn

def turn():
    g = Svg(1180, 470, "One turn of Freehold as the engine sees it")
    g.text(32, 44, "A turn", 22, weight=700)
    g.text(32, 68, "Circles are decisions, diamonds are chance. Debts pause the turn until they are raised or the "
                   "debtor goes bankrupt.", 13.5, TEXT2)

    def node(x, y, label, kind="decision", sub="", above=False):
        if kind == "chance":
            g.diamond(x, y, 34, "#2a2a1a", stroke=YELLOW)
        elif kind == "plain":
            g.circle(x, y, 34, CARD, stroke=TEXT2)
        else:
            g.circle(x, y, 34, "#16294a", stroke=BLUE)
        g.text(x, y + 5, label, 13, anchor="middle", weight=600)
        if sub:
            g.text(x, y - 46 if above else y + 56, sub, 11.5, TEXT2, anchor="middle")

    top, mid, bot = 150, 215, 290
    node(90, mid, "Lockup?", "decision", "pay, pass or roll")
    node(240, mid, "roll", "chance", "15 outcomes", above=True)
    node(390, mid, "land", "plain")
    node(560, top, "buy?", "decision", "unowned deed", above=True)
    node(730, top, "bid", "decision", "sealed, 17 levels", above=True)
    node(560, bot, "card", "chance", "fair draw from what is left")
    node(730, bot, "raise", "decision", "sell / mortgage")
    node(900, mid, "deal", "decision", "3+ players")
    node(1070, mid, "manage", "decision", "build, mortgage, end", above=True)
    g.line([(124, mid), (204, mid)])
    g.line([(274, mid), (354, mid)])
    g.line([(420, mid - 16), (528, top + 10)])
    g.line([(420, mid + 16), (528, bot - 10)])
    g.line([(594, top), (694, top)])
    g.text(644, top - 8, "declined", 11, TEXT2, anchor="middle")
    g.line([(762, top + 12), (868, mid - 14)])
    g.line([(594, bot), (694, bot)])
    g.text(644, bot - 8, "owes", 11, TEXT2, anchor="middle")
    g.line([(762, bot - 12), (868, mid + 14)])
    g.line([(424, mid), (864, mid)], dash="3 5")
    g.text(644, mid - 7, "nothing to decide", 11, TEXT2, anchor="middle")
    g.line([(934, mid), (1034, mid)])
    g.line([(1070, mid + 34), (1070, 385), (240, 385), (240, mid + 40)], dash="5 4")
    g.text(655, 405, "a double rolls again; a third double goes to the Lockup", 12, TEXT2, anchor="middle")
    g.text(590, 446, "rent, duty and fines become debts; the debtor raises cash or is bankrupt, and its assets go to "
                     "the creditor", 12, TEXT2, anchor="middle")
    g.save("turn.svg")


# ------------------------------------------------------------------------------------------ search

def search():
    g = Svg(1180, 520, "Gumbel tree search with chance nodes and a value per player")
    g.text(32, 44, "Search", 22, weight=700)
    g.text(32, 68, "Sequential halving over a few sampled moves at the root; PUCT for the player to move below; "
                   "chance nodes visited in proportion to their odds.", 13.5, TEXT2)
    root = (590, 120)
    g.circle(*root, 26, "#16294a", stroke=BLUE)
    g.text(root[0], root[1] + 5, "you", 13, anchor="middle", weight=600)
    g.text(root[0] + 40, root[1] - 18, "k = 8 moves sampled with Gumbel noise; budget halved", 12, TEXT2)
    g.text(root[0] + 40, root[1] - 2, "between rounds until one move is left", 12, TEXT2)
    kids = [(250, "build", 0.61), (480, "mortgage", 0.52), (700, "end turn", 0.57), (930, "build x2", 0.49)]
    for x, lab, q in kids:
        g.line([(root[0], root[1] + 26), (x, 222)])
    for k, (x, lab, q) in enumerate(kids):
        if lab == "end turn":
            g.diamond(x, 250, 26, "#2a2a1a", stroke=YELLOW)
        else:
            g.circle(x, 250, 22, "#16294a", stroke=BLUE)
        g.text(x - 34, 255, lab, 12.5, TEXT2, anchor="end")
        g.text(x + 34, 255, f"Q {q:.2f}", 12.5, anchor="start", family=MONO)
    # chance under 'end turn'
    cx = 700
    outs = [(560, "1/36"), (640, "2/36"), (720, "6/36"), (800, "2/36"), (870, "...")]
    for x, p in outs:
        g.line([(cx, 276), (x, 343)], w=1.2, arrow=False)
        g.circle(x, 358, 15, "#1e2f2a", stroke=AQUA)
        g.text(x, 389, p, 11, TEXT2, anchor="middle", family=MONO)
    g.text(cx, 410, "next player's roll: visits follow the exact odds", 12, TEXT2, anchor="middle")
    g.box(80, 420, 470, 76, fill=CARD)
    g.text(98, 446, "leaf: the network's forecast for every seat", 13, weight=600)
    g.text(98, 468, "(0.34, 0.21, 0.27, 0.18): backed up as a vector, each", 12.5, TEXT2, family=FONT)
    g.text(98, 486, "player choosing by its own share (max-n)", 12.5, TEXT2)
    g.box(620, 420, 520, 76, fill=CARD)
    g.text(638, 446, "result: improved policy  softmax(log prior + Q / tau)", 13, weight=600)
    g.text(638, 468, "unvisited moves keep their prior; the move played is", 12.5, TEXT2)
    g.text(638, 486, "the survivor of sequential halving", 12.5, TEXT2)
    g.save("search.svg")


# ------------------------------------------------------------------------------------------ luck

def luck():
    g = Svg(1180, 430, "Luck accounting: realised forecast minus expected forecast at every roll and card")
    g.text(32, 44, "Luck accounting", 22, weight=700)
    g.text(32, 68, "At every roll and card the engine expands all outcomes to the next decision and the network "
                   "forecasts each one.", 13.5, TEXT2)
    g.text(32, 112, "you stand on Grist Lane", 12.5, TEXT2, italic=True)
    g.diamond(110, 225, 34, "#2a2a1a", stroke=YELLOW)
    g.text(110, 230, "roll", 13, anchor="middle", weight=600)
    g.text(352, 112, "odds", 11.5, TEXT2, family=MONO)
    g.text(430, 112, "outcome", 11.5, TEXT2)
    g.text(640, 112, "your forecast", 11.5, TEXT2)
    outs = [(1 / 36, 0.31, "double 1s: buy Canal Barge?", False), (2 / 36, 0.22, "3: rent on Hemp Row", True),
            (5 / 36, 0.29, "6: Plaza, nothing happens", False), (5 / 36, 0.26, "8: Fortune card", False),
            (1 / 36, 0.33, "double 6s: buy Funicular?", False)]
    ys = [140, 185, 230, 275, 320]
    for (pr, v, lab, hit), y in zip(outs, ys):
        g.line([(146, 225), (316, y)], w=1.2, arrow=False)
        g.circle(330, y, 12, AQUA if hit else "#1e2f2a", stroke=AQUA)
        g.text(352, y + 4, f"{pr:.3f}", 12, TEXT2, family=MONO)
        g.text(430, y + 4, lab, 12.5, TEXT if hit else TEXT2, weight=600 if hit else 400)
        g.text(640, y + 4, f"{v:.0%}", 12.5, TEXT, family=MONO)
        if hit:
            g.text(690, y + 4, "<- rolled", 12, AQUA, family=MONO)
    g.text(430, 356, "... 15 outcomes in all, doubles counted apart;", 12, TEXT2, italic=True)
    g.text(430, 374, "a card draw branches on what is left in its deck", 12, TEXT2, italic=True)
    g.text(430, 406, "expected over all outcomes: 28%", 12.5, TEXT, family=MONO)
    g.box(790, 112, 360, 250, fill=CARD)
    g.text(810, 142, "luck = realised - expected", 15, weight=600)
    g.text(810, 166, "here: 22% - 28% = -6 points", 13, AQUA, family=MONO)
    g.text(810, 202, "Its expectation is exactly zero, whatever", 12.5, TEXT2)
    g.text(810, 222, "the forecaster. Summed over a game and", 12.5, TEXT2)
    g.text(810, 242, "taken from the result, it leaves an", 12.5, TEXT2)
    g.text(810, 262, "unbiased score with most of the dice", 12.5, TEXT2)
    g.text(810, 282, "noise gone, so fewer games are needed", 12.5, TEXT2)
    g.text(810, 302, "to tell two players apart.", 12.5, TEXT2)
    g.text(810, 338, "numbers on this page are illustrative", 11, TEXT2, italic=True)
    g.save("luck.svg")


if __name__ == "__main__":
    network()
    pipeline()
    turn()
    search()
    luck()
