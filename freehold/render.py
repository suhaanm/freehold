"""Draw Freehold positions: the board, the players, the network's forecast and the running luck.

A frame is 1600 x 900: the board on the left, the table on the right. Fonts come from the system when it has
them, with DejaVu (bundled with matplotlib) as the fallback, so the output looks the same anywhere that has
either.
"""
from __future__ import annotations

import math
import os
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import board as B

W, H = 1600, 900
BG = (13, 19, 33)
INNER = (20, 29, 48)
TILE = (240, 232, 214)
EDGE = (52, 58, 74)
DARK = (28, 33, 46)
LIGHT = (234, 228, 214)
MUTED = (140, 150, 170)
GOLD = (214, 178, 98)
PLAYER = [(255, 93, 143), (61, 184, 255), (255, 196, 61), (52, 211, 140)]

BX, BY, BS = 24, 24, 852   # board origin and size
C = 108                    # corner size
TW = (BS - 2 * C) / 9      # tile width


# ------------------------------------------------------------------------------------------ fonts

_FONT_CANDIDATES = {
    "title": [("/System/Library/Fonts/Supplemental/Didot.ttc", "Bold"), ("/System/Library/Fonts/Supplemental/Georgia Bold.ttf", None)],
    "serif": [("/System/Library/Fonts/Supplemental/Georgia.ttf", None)],
    "serif_i": [("/System/Library/Fonts/Supplemental/Georgia Italic.ttf", None)],
    "cond": [("/System/Library/Fonts/Avenir Next Condensed.ttc", "Medium")],
    "cond_b": [("/System/Library/Fonts/Avenir Next Condensed.ttc", "Demi Bold")],
    "ui": [("/System/Library/Fonts/Avenir Next.ttc", "Medium")],
    "ui_b": [("/System/Library/Fonts/Avenir Next.ttc", "Demi Bold")],
    "mono": [("/System/Library/Fonts/Menlo.ttc", "Regular")],
}
_FALLBACK = {"title": "DejaVuSerif-Bold.ttf", "serif": "DejaVuSerif.ttf", "serif_i": "DejaVuSerif-Italic.ttf",
             "cond": "DejaVuSansCondensed.ttf", "cond_b": "DejaVuSansCondensed-Bold.ttf", "ui": "DejaVuSans.ttf",
             "ui_b": "DejaVuSans-Bold.ttf", "mono": "DejaVuSansMono.ttf"}


@lru_cache(maxsize=None)
def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    for path, style in _FONT_CANDIDATES.get(kind, []):
        if not os.path.exists(path):
            continue
        for idx in range(12):
            try:
                f = ImageFont.truetype(path, size, index=idx)
            except OSError:
                break
            if style is None or f.getname()[1] == style:
                return f
    try:
        import matplotlib
        p = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf", _FALLBACK[kind])
        return ImageFont.truetype(p, size)
    except Exception:
        return ImageFont.load_default(size)


def text_w(f, s: str) -> float:
    return f.getlength(s)


def wrap(f, s: str, width: float) -> list[str]:
    words, lines, cur = s.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if text_w(f, t) <= width or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def hexrgb(h: str) -> tuple:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def mix(a, b, t):
    return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))


# ------------------------------------------------------------------------------------------ geometry

def tile_rect(pos: int) -> tuple[float, float, float, float, str]:
    """(x0, y0, x1, y1, side): side says where the board's inside is: up, right, down, left, or corner."""
    x0, y0, s = BX, BY, BS
    if pos == 0:
        return x0 + s - C, y0 + s - C, x0 + s, y0 + s, "corner"
    if pos < 10:
        xr = x0 + s - C - (pos - 1) * TW
        return xr - TW, y0 + s - C, xr, y0 + s, "up"
    if pos == 10:
        return x0, y0 + s - C, x0 + C, y0 + s, "corner"
    if pos < 20:
        yb = y0 + s - C - (pos - 11) * TW
        return x0, yb - TW, x0 + C, yb, "right"
    if pos == 20:
        return x0, y0, x0 + C, y0 + C, "corner"
    if pos < 30:
        xl = x0 + C + (pos - 21) * TW
        return xl, y0, xl + TW, y0 + C, "down"
    if pos == 30:
        return x0 + s - C, y0, x0 + s, y0 + C, "corner"
    yt = y0 + C + (pos - 31) * TW
    return x0 + s - C, yt, x0 + s, yt + TW, "left"


BAND = 17


def band_rect(pos):
    x0, y0, x1, y1, side = tile_rect(pos)
    if side == "up":
        return x0, y0, x1, y0 + BAND
    if side == "down":
        return x0, y1 - BAND, x1, y1
    if side == "right":
        return x1 - BAND, y0, x1, y1
    if side == "left":
        return x0, y0, x0 + BAND, y1
    return None


def body_rect(pos):
    """Tile area outside the colour band."""
    x0, y0, x1, y1, side = tile_rect(pos)
    if side == "up":
        return x0, y0 + BAND, x1, y1
    if side == "down":
        return x0, y0, x1, y1 - BAND
    if side == "right":
        return x0, y0, x1 - BAND, y1
    if side == "left":
        return x0 + BAND, y0, x1, y1
    return x0, y0, x1, y1


def outer_strip(pos, t=5):
    x0, y0, x1, y1, side = tile_rect(pos)
    if side == "up":
        return x0 + 1, y1 - t, x1 - 1, y1 - 1
    if side == "down":
        return x0 + 1, y0 + 1, x1 - 1, y0 + t
    if side == "right":
        return x0 + 1, y0 + 1, x0 + t, y1 - 1
    if side == "left":
        return x1 - t, y0 + 1, x1 - 1, y1 - 1
    return None


# ------------------------------------------------------------------------------------------ icons

def star(d, cx, cy, r, fill):
    pts = []
    for k in range(10):
        a = -math.pi / 2 + k * math.pi / 5
        rr = r if k % 2 == 0 else r * 0.45
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    d.polygon(pts, fill=fill)


def columns(d, cx, cy, r, fill):
    d.polygon([(cx - r, cy - r * 0.35), (cx + r, cy - r * 0.35), (cx, cy - r)], fill=fill)
    for k in (-0.7, 0, 0.7):
        d.rectangle([cx + k * r - r * 0.13, cy - r * 0.3, cx + k * r + r * 0.13, cy + r * 0.6], fill=fill)
    d.rectangle([cx - r, cy + r * 0.62, cx + r, cy + r * 0.8], fill=fill)


def rail(d, cx, cy, r, fill):
    d.line([(cx - r, cy - r * 0.3), (cx + r, cy - r * 0.3)], fill=fill, width=2)
    d.line([(cx - r, cy + r * 0.3), (cx + r, cy + r * 0.3)], fill=fill, width=2)
    for k in range(-2, 3):
        x = cx + k * r * 0.42
        d.line([(x, cy - r * 0.55), (x, cy + r * 0.55)], fill=fill, width=2)


def flame(d, cx, cy, r, fill):
    d.polygon([(cx, cy - r), (cx + r * 0.6, cy + r * 0.2), (cx + r * 0.35, cy + r * 0.8), (cx - r * 0.35, cy + r * 0.8),
               (cx - r * 0.6, cy + r * 0.2)], fill=fill)


def bolt(d, cx, cy, r, fill):
    d.polygon([(cx + r * 0.2, cy - r), (cx - r * 0.55, cy + r * 0.1), (cx - r * 0.05, cy + r * 0.1),
               (cx - r * 0.25, cy + r), (cx + r * 0.55, cy - r * 0.15), (cx + r * 0.05, cy - r * 0.15)], fill=fill)


def die(d, x, y, s, v, fill=(250, 247, 240), pip=DARK):
    d.rounded_rectangle([x, y, x + s, y + s], radius=s * 0.18, fill=fill, outline=(0, 0, 0), width=1)
    spots = {1: [(1, 1)], 2: [(0, 0), (2, 2)], 3: [(0, 0), (1, 1), (2, 2)], 4: [(0, 0), (0, 2), (2, 0), (2, 2)],
             5: [(0, 0), (0, 2), (1, 1), (2, 0), (2, 2)], 6: [(0, 0), (0, 2), (1, 0), (1, 2), (2, 0), (2, 2)]}[v]
    r = s * 0.09
    for i, j in spots:
        cx, cy = x + s * (0.25 + 0.25 * j), y + s * (0.25 + 0.25 * i)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=pip)


# ------------------------------------------------------------------------------------------ static board

def _center_text(d, box, lines, f, fill, gap=1.0):
    x0, y0, x1, y1 = box
    hs = [f.getbbox("Hg")[3] - f.getbbox("Hg")[1] for _ in lines]
    total = sum(hs) + gap * 3 * (len(lines) - 1)
    y = (y0 + y1) / 2 - total / 2
    for ln, h in zip(lines, hs):
        d.text(((x0 + x1) / 2 - text_w(f, ln) / 2, y - f.getbbox("Hg")[1]), ln, font=f, fill=fill)
        y += h + gap * 3


@lru_cache(maxsize=1)
def base_board() -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([BX + C, BY + C, BX + BS - C, BY + BS - C], fill=INNER)
    fname, fprice, fcap = font("cond", 12), font("mono", 10), font("cond_b", 13)
    for pos, sp in enumerate(B.SPACES):
        x0, y0, x1, y1, side = tile_rect(pos)
        d.rectangle([x0, y0, x1, y1], fill=TILE, outline=EDGE, width=1)
        bx0, by0, bx1, by1 = body_rect(pos)
        if sp.kind == B.K_STREET:
            d.rectangle(band_rect(pos), fill=hexrgb(B.GROUPS[sp.group].color), outline=EDGE, width=1)
        if side == "corner":
            continue
        horiz = side in ("up", "down")
        width = (bx1 - bx0) - 8
        # name, icon, price: laid out from the inside edge outwards
        label = sp.name if sp.kind not in (B.K_FORTUNE, B.K_CIVIC) else sp.name.upper()
        f = fname if sp.kind not in (B.K_FORTUNE, B.K_CIVIC) else fcap
        lines = wrap(f, label, width)
        price = {B.K_STREET: sp.price, B.K_LINE: sp.price, B.K_UTIL: sp.price}.get(sp.kind)
        sub = f"{price}" if price else (f"pay {sp.tax}" if sp.kind == B.K_TAX else "")
        icon = {B.K_FORTUNE: star, B.K_CIVIC: columns, B.K_LINE: rail}.get(sp.kind)
        if sp.kind == B.K_UTIL:
            icon = flame if pos == 13 else bolt
        if horiz:
            name_box = (bx0 + 2, by0 + 4, bx1 - 2, by0 + 4 + 15 * len(lines)) if side == "up" else \
                (bx0 + 2, by1 - 4 - 15 * len(lines), bx1 - 2, by1 - 4)
            _center_text(d, name_box, lines, f, DARK, gap=0.3)
            cy = (by0 + by1) / 2 + (8 if side == "up" else -8)
            price_y = by1 - 15 if side == "up" else by0 + 4
        else:
            name_box = (bx0 + 4, by0 + 3, bx1 - 4, by0 + 3 + 15 * len(lines)) if True else None
            _center_text(d, (bx0 + 4, by0 + 2, bx1 - 4, by1 - 18), lines, f, DARK, gap=0.3)
            cy = None
            price_y = by1 - 15
        if icon is not None:
            if horiz:
                icon(d, (bx0 + bx1) / 2, cy + (6 if sp.kind in (B.K_FORTUNE, B.K_CIVIC) else 4), 11,
                     GOLD if sp.kind == B.K_FORTUNE else (96, 104, 124))
            else:
                ix = bx0 + 14 if side == "right" else bx1 - 14
                icon(d, ix, by1 - 12, 8, GOLD if sp.kind == B.K_FORTUNE else (96, 104, 124))
        if sub:
            d.text(((bx0 + bx1) / 2 - text_w(fprice, sub) / 2, price_y), sub, font=fprice, fill=(90, 96, 112))
    # corners
    fc, fs = font("ui_b", 15), font("cond", 12)
    x0, y0, x1, y1, _ = tile_rect(0)
    _center_text(d, (x0, y0 + 8, x1, y0 + 48), ["PAYDAY"], fc, DARK)
    _center_text(d, (x0, y0 + 40, x1, y0 + 62), [f"collect {B.SALARY}"], fs, (90, 96, 112))
    ax, ay = (x0 + x1) / 2, y1 - 26
    d.polygon([(ax - 30, ay), (ax - 12, ay - 12), (ax - 12, ay - 5), (ax + 30, ay - 5), (ax + 30, ay + 5),
               (ax - 12, ay + 5), (ax - 12, ay + 12)], fill=(196, 72, 60))
    x0, y0, x1, y1, _ = tile_rect(10)
    jx0, jy0, jx1, jy1 = x0 + 34, y0, x1, y1 - 34
    d.rectangle([jx0, jy0, jx1, jy1], fill=(214, 204, 184), outline=EDGE)
    for k in range(1, 6):
        xx = jx0 + (jx1 - jx0) * k / 6
        d.line([(xx, jy0 + 4), (xx, jy1 - 4)], fill=(70, 74, 86), width=2)
    lf = font("ui_b", 12)
    lw = text_w(lf, "LOCKUP") + 10
    lx = (jx0 + jx1) / 2 - lw / 2
    d.rectangle([lx, jy1 - 22, lx + lw, jy1 - 6], fill=TILE, outline=EDGE)
    d.text((lx + 5, jy1 - 22), "LOCKUP", font=lf, fill=DARK)
    d.text((x0 + 6, y1 - 26), "visiting", font=fs, fill=(90, 96, 112))
    x0, y0, x1, y1, _ = tile_rect(20)
    _center_text(d, (x0, y0 + 16, x1, y0 + 40), ["PLAZA"], fc, DARK)
    cx, cy = (x0 + x1) / 2, y0 + 70
    d.ellipse([cx - 20, cy - 20, cx + 20, cy + 20], outline=(70, 130, 160), width=3)
    d.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], fill=(110, 170, 200))
    x0, y0, x1, y1, _ = tile_rect(30)
    _center_text(d, (x0, y0 + 16, x1, y0 + 40), ["ARREST"], fc, DARK)
    _center_text(d, (x0, y0 + 44, x1, y0 + 64), ["go to the Lockup"], fs, (90, 96, 112))
    d.polygon([(x0 + 54, y0 + 74), (x0 + 74, y0 + 94), (x0 + 54, y0 + 94)], fill=(196, 72, 60))
    # title in the middle of the board
    tf = font("title", 64)
    t = "FREEHOLD"
    cx = BX + BS / 2
    d.text((cx - text_w(tf, t) / 2, BY + C + 34), t, font=tf, fill=GOLD)
    sf = font("serif_i", 17)
    s2 = "a game of land, rent and bargains"
    d.text((cx - text_w(sf, s2) / 2, BY + C + 112), s2, font=sf, fill=MUTED)
    return img


# ------------------------------------------------------------------------------------------ dynamic layers

def token_spots(pos: int, k: int, in_jail: bool):
    """Tokens stand just inside the board, next to their space, so the space stays readable."""
    x0, y0, x1, y1, side = tile_rect(pos)
    if pos == 10 and in_jail:
        cx, cy = x0 + 34 + (x1 - x0 - 34) / 2, y0 + (y1 - y0 - 34) / 2 - 4
        off = [(-12, -12), (12, -12), (-12, 12), (12, 12)][k]
        return cx + off[0], cy + off[1]
    r, gap = 14, 23
    a, b = k % 2, k // 2  # two across, then a second row further in
    if side == "up":
        return (x0 + x1) / 2 + (a - 0.5) * gap, y0 - r - b * gap
    if side == "down":
        return (x0 + x1) / 2 + (a - 0.5) * gap, y1 + r + b * gap
    if side == "right":
        return x1 + r + b * gap, (y0 + y1) / 2 + (a - 0.5) * gap
    if side == "left":
        return x0 - r - b * gap, (y0 + y1) / 2 + (a - 0.5) * gap
    # corners: diagonally inwards from the inside corner
    inx = x1 if x0 < BX + 1 else x0
    iny = y1 if y0 < BY + 1 else y0
    sx = 1 if inx == x1 else -1
    sy = 1 if iny == y1 else -1
    return inx + sx * (r + a * gap), iny + sy * (r + b * gap)


def draw_state(img: Image.Image, s: dict, focus: int = -1, names=None):
    """Owners, buildings, mortgages and tokens over the board."""
    over = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    for pos in B.PROPERTIES:
        o = int(s["owner"][pos])
        x0, y0, x1, y1, side = tile_rect(pos)
        if o >= 0:
            col = PLAYER[o]
            d.rectangle([x0 + 1, y0 + 1, x1 - 1, y1 - 1], fill=col + (58,))
            d.rectangle(outer_strip(pos, 6), fill=col + (255,))
        if s["mortgaged"][pos]:
            d.rectangle([x0 + 1, y0 + 1, x1 - 1, y1 - 1], fill=(40, 44, 56, 150))
            for k in range(-int(x1 - x0), int(y1 - y0), 9):
                d.line([(x0 + max(0, -k), y0 + max(0, k)), (x0 + min(x1 - x0, y1 - y0 - k), y0 + min(y1 - y0, k + x1 - x0))],
                       fill=(230, 230, 230, 90), width=1)
    img.paste(Image.alpha_composite(img.convert("RGBA"), over).convert("RGB"))
    d = ImageDraw.Draw(img)
    for pos in B.STREETS:
        h = int(s["houses"][pos])
        if h == 0:
            continue
        bx0, by0, bx1, by1 = band_rect(pos)
        horiz = (bx1 - bx0) > (by1 - by0)
        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
        if h == 5:
            if horiz:
                d.rounded_rectangle([cx - 18, cy - 6, cx + 18, cy + 6], radius=2, fill=(150, 30, 40),
                                    outline=(255, 236, 200), width=2)
            else:
                d.rounded_rectangle([cx - 6, cy - 18, cx + 6, cy + 18], radius=2, fill=(150, 30, 40),
                                    outline=(255, 236, 200), width=2)
        else:
            for k in range(h):
                t = (k - (h - 1) / 2) * 15
                x, y = (cx + t, cy) if horiz else (cx, cy + t)
                d.rectangle([x - 5, y - 5, x + 5, y + 5], fill=(46, 160, 90), outline=(255, 255, 255), width=1)
    if 0 <= focus < B.N_SPACES:
        x0, y0, x1, y1, _ = tile_rect(focus)
        d.rectangle([x0 - 1, y0 - 1, x1 + 1, y1 + 1], outline=GOLD, width=4)
    groups = {}
    for p in range(s["np"]):
        if not s["alive"][p]:
            continue
        key = (int(s["pos"][p]), bool(s["in_jail"][p]))
        groups.setdefault(key, []).append(p)
    ft = font("ui_b", 12)
    for (pos, jail), ps in groups.items():
        for k, p in enumerate(ps):
            x, y = token_spots(pos, k, jail)
            r = 11
            d.ellipse([x - r + 1, y - r + 2, x + r + 1, y + r + 2], fill=(0, 0, 0))
            d.ellipse([x - r, y - r, x + r, y + r], fill=PLAYER[p], outline=(255, 255, 255), width=2)
            ch = (names[p] if names else "ABCD"[p])[0]
            d.text((x - text_w(ft, ch) / 2, y - 8), ch, font=ft, fill=DARK)


def draw_center(img, s: dict, caption_log: list, dice=None, card=None, round_label: str = ""):
    d = ImageDraw.Draw(img)
    cx = BX + BS / 2
    f = font("ui", 16)
    if round_label:
        d.text((cx - text_w(f, round_label) / 2, BY + C + 146), round_label, font=f, fill=LIGHT)
    if card is not None:
        deck, idx = card
        cw, ch = 300, 170
        x0, y0 = cx - cw / 2, BY + C + 190
        d.rounded_rectangle([x0, y0, x0 + cw, y0 + ch], radius=12, fill=(250, 244, 230) if deck == 0 else (232, 240, 247),
                            outline=GOLD if deck == 0 else (90, 120, 160), width=3)
        hf = font("ui_b", 16)
        title = "FORTUNE" if deck == 0 else "CIVIC"
        d.text((cx - text_w(hf, title) / 2, y0 + 12), title, font=hf, fill=DARK)
        tf = font("serif", 15)
        lines = wrap(tf, B.DECKS[deck][idx].text, cw - 36)
        for k, ln in enumerate(lines[:5]):
            d.text((cx - text_w(tf, ln) / 2, y0 + 46 + k * 22), ln, font=tf, fill=DARK)
    elif dice is not None:
        s_ = 64
        die(d, cx - s_ - 10, BY + C + 210, s_, dice[0])
        die(d, cx + 10, BY + C + 210, s_, dice[1])
        tot = f"{dice[0] + dice[1]}" + ("  double" if dice[0] == dice[1] else "")
        tf = font("ui", 16)
        d.text((cx - text_w(tf, tot) / 2, BY + C + 286), tot, font=tf, fill=MUTED)
    # event log
    lf, lfb = font("ui", 15), font("ui_b", 16)
    y = BY + BS - C - 64
    for k, cap in enumerate(caption_log[:5]):
        ff = lfb if k == 0 else lf
        lines = wrap(ff, cap, BS - 2 * C - 40)
        col = LIGHT if k == 0 else mix(MUTED, INNER, min(0.75, 0.18 * k))
        for ln in reversed(lines):
            y -= 21
            d.text((BX + C + 20, y), ln, font=ff, fill=col)
        y -= 7
        if y < BY + C + 380:
            break


def draw_panel(img, s: dict, names: list, win=None, luck=None, history=None, header: str = "", subheader: str = ""):
    d = ImageDraw.Draw(img)
    x0, x1 = 904, W - 24
    hf, sf = font("ui_b", 22), font("ui", 15)
    d.text((x0, 26), header, font=hf, fill=LIGHT)
    if subheader:
        d.text((x0, 56), subheader, font=sf, fill=MUTED)
    n = s["np"]
    row_h = 92
    y = 92
    nf, cf, wf = font("ui_b", 19), font("mono", 15), font("ui_b", 26)
    smallf = font("ui", 13)
    for p in range(n):
        alive = bool(s["alive"][p])
        col = PLAYER[p] if alive else mix(PLAYER[p], BG, 0.6)
        is_turn = alive and s["decider"] == p and s["phase"] != "over"
        d.rounded_rectangle([x0, y, x1, y + row_h - 10], radius=10, fill=(24, 34, 56) if is_turn else (18, 26, 44),
                            outline=col if is_turn else (34, 44, 66), width=2)
        d.ellipse([x0 + 14, y + 14, x0 + 42, y + 42], fill=col, outline=(255, 255, 255), width=2)
        d.text((x0 + 28 - text_w(font("ui_b", 14), names[p][0]) / 2, y + 18), names[p][0], font=font("ui_b", 14),
               fill=DARK)
        status = "" if alive else "bankrupt"
        if alive and s["in_jail"][p]:
            status = "in the Lockup"
        d.text((x0 + 54, y + 12), names[p], font=nf, fill=LIGHT if alive else MUTED)
        if status:
            d.text((x0 + 54 + text_w(nf, names[p]) + 10, y + 17), status, font=smallf, fill=MUTED)
        if alive:
            d.text((x0 + 54, y + 40), f"cash {int(s['cash'][p]):>5,}   worth {int(s['worth'][p]):>5,}", font=cf,
                   fill=(200, 206, 220))
        # deeds owned, by district
        gx = x0 + 330
        for g in range(B.N_GROUPS + 2):
            mem = B.GROUP_MEMBERS[g]
            gcol = hexrgb(B.GROUPS[g].color) if g < B.N_GROUPS else (150, 156, 170)
            for k, pos in enumerate(mem):
                yy = y + 14 + k * 13
                owned = int(s["owner"][pos]) == p
                if owned and s["mortgaged"][pos]:
                    d.rectangle([gx, yy, gx + 10, yy + 10], outline=gcol, width=2)
                elif owned:
                    d.rectangle([gx, yy, gx + 10, yy + 10], fill=gcol)
                    if s["houses"][pos] == 5:
                        d.rectangle([gx + 3, yy + 3, gx + 7, yy + 7], fill=(150, 30, 40))
                    elif s["houses"][pos] > 0:
                        d.rectangle([gx + 3, yy + 3, gx + 7, yy + 7], fill=(255, 255, 255))
                else:
                    d.rectangle([gx, yy, gx + 10, yy + 10], outline=(48, 58, 80), width=1)
            gx += 15
        if win is not None:
            pct = f"{100 * float(win[p]):.0f}%"
            d.text((x1 - 16 - text_w(wf, pct), y + 8), pct, font=wf, fill=col if alive else MUTED)
            bw = 150
            d.rectangle([x1 - 16 - bw, y + 48, x1 - 16, y + 56], fill=(34, 44, 66))
            d.rectangle([x1 - 16 - bw, y + 48, x1 - 16 - bw + bw * float(win[p]), y + 56], fill=col)
        if luck is not None and alive or (luck is not None and not alive):
            lv = float(luck[p]) * 100
            lt = f"luck {lv:+.0f}"
            d.text((x0 + 54, y + 62), lt, font=smallf, fill=(130, 200, 150) if lv >= 0 else (230, 120, 120))
        y += row_h
    # forecast chart
    if history is not None and len(history) > 1:
        cy0, cy1 = y + 34, H - 34
        d.text((x0, y + 6), "chance of winning, as the network sees it", font=sf, fill=MUTED)
        cx0, cx1 = x0 + 34, x1 - 8
        d.rectangle([cx0, cy0, cx1, cy1], outline=(40, 50, 74), width=1)
        for frac in (0.25, 0.5, 0.75):
            yy = cy1 - (cy1 - cy0) * frac
            d.line([(cx0, yy), (cx1, yy)], fill=(32, 42, 64), width=1)
            d.text((x0, yy - 8), f"{int(frac * 100)}%", font=font("ui", 12), fill=(110, 120, 140))
        hist = np.asarray(history)
        total = max(len(hist), int(hist.shape[0] * 1.0))
        span = max(total - 1, 1)
        for p in range(n):
            pts = [(cx0 + (cx1 - cx0) * i / span, cy1 - (cy1 - cy0) * float(hist[i, p])) for i in range(len(hist))]
            d.line(pts, fill=PLAYER[p], width=3, joint="curve")
            d.ellipse([pts[-1][0] - 4, pts[-1][1] - 4, pts[-1][0] + 4, pts[-1][1] + 4], fill=PLAYER[p])


def render(s: dict, names: list, caption_log: list, win=None, luck=None, history=None, dice=None, card=None,
           focus: int = -1, header: str = "", subheader: str = "", round_label: str = "") -> Image.Image:
    img = base_board().copy()
    draw_state(img, s, focus, names)
    draw_center(img, s, caption_log, dice, card, round_label)
    draw_panel(img, s, names, win, luck, history, header, subheader)
    return img
