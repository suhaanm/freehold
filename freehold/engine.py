"""ctypes bindings for the C++ engine (engine/libfreehold.so)."""
from __future__ import annotations

import ctypes
import os

import numpy as np

_LIB_PATH = os.environ.get(
    "FREEHOLD_LIB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine", "libfreehold.so"))
lib = ctypes.CDLL(os.path.abspath(_LIB_PATH))

_vp = ctypes.c_void_p
_i32p = ctypes.POINTER(ctypes.c_int32)
_u8p = ctypes.POINTER(ctypes.c_uint8)
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)
_u64p = ctypes.POINTER(ctypes.c_uint64)


def _sig(name, res, *args):
    fn = getattr(lib, name)
    fn.restype = res
    fn.argtypes = list(args)
    return fn


for _n in ("fh_obs_dim", "fh_num_actions", "fh_info_dim", "fh_desc_dim", "fh_snap_dim", "fh_max_cands",
           "fh_game_bytes", "fh_phase_offset"):
    _sig(_n, ctypes.c_int)
_sig("fh_feature_layout", ctypes.c_char_p)
_sig("fh_dims", None, _i32p)
_sig("fh_tables", None, _i32p, _i32p, _i32p, _i32p, _i32p, _i32p, _f32p)
_sig("fh_bid_amount", ctypes.c_int, ctypes.c_int, ctypes.c_int)
_sig("venv_obs_other", None, _vp, ctypes.c_int, _i32p, _u64p, _f32p, _i32p)
_sig("game_debug_set", None, _vp, ctypes.c_int, ctypes.c_int, ctypes.c_int)
_sig("game_debug_get", ctypes.c_int, _vp, ctypes.c_int, ctypes.c_int)
_sig("game_rent", ctypes.c_int, _vp, ctypes.c_int, ctypes.c_int, ctypes.c_int)
_sig("game_value_obs", ctypes.c_int, _vp, _f32p)
_sig("venv_create", _vp, ctypes.c_int, ctypes.c_int)
_sig("venv_free", None, _vp)
_sig("venv_size", ctypes.c_int, _vp)
_sig("venv_reset", None, _vp, ctypes.c_int, _i32p, _i32p, _i32p, _u64p, ctypes.c_int, ctypes.c_int)
_sig("venv_step", None, _vp, ctypes.c_int, _i32p, _i32p)
_sig("venv_info", None, _vp, _i32p)
_sig("venv_obs", None, _vp, ctypes.c_int, _i32p, _f32p, _u8p)
_sig("venv_obs_seat", None, _vp, ctypes.c_int, _i32p, _i32p, _f32p)
_sig("venv_trade_counts", None, _vp, ctypes.c_int, _i32p, _i32p)
_sig("venv_trade_obs", None, _vp, ctypes.c_int, _i32p, _i32p, _f32p, _i32p)
_sig("venv_respond_obs", None, _vp, ctypes.c_int, _i32p, _f32p)
_sig("venv_offer", None, _vp, ctypes.c_int, _i32p)
_sig("venv_get_bytes", None, _vp, ctypes.c_int, _u8p)
_sig("venv_set_bytes", None, _vp, ctypes.c_int, _u8p)
_sig("venv_set_ctrl", None, _vp, ctypes.c_int, _i32p)
_sig("venv_advance", None, _vp, ctypes.c_int, _i32p)
_sig("venv_show_styles", None, _vp, ctypes.c_int)
_sig("venv_final", None, _vp, ctypes.c_int, _i32p, _i32p)
_sig("venv_snapshot", None, _vp, ctypes.c_int, _i32p)
_sig("game_new", _vp, ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_int)
_sig("game_free", None, _vp)
_sig("game_copy", None, _vp, _vp)
_sig("game_get_bytes", None, _vp, _u8p)
_sig("game_set_bytes", None, _vp, _u8p)
_sig("game_snapshot", None, _vp, _i32p)
for _n in ("game_phase", "game_decider", "game_kind", "game_is_chance", "game_winner"):
    _sig(_n, ctypes.c_int, _vp)
_sig("game_obs", None, _vp, ctypes.c_int, _f32p)
_sig("game_legal", ctypes.c_int, _vp, _u8p)
_sig("game_apply", None, _vp, ctypes.c_int)
_sig("game_outcomes", ctypes.c_int, _vp, _i32p, _f64p)
_sig("game_apply_outcome", None, _vp, ctypes.c_int)
_sig("game_net_worth", ctypes.c_int, _vp, ctypes.c_int)
_sig("game_trades", ctypes.c_int, _vp, _i32p)
_sig("game_trade_choice", None, _vp, ctypes.c_int)
_sig("game_bot_action", ctypes.c_int, _vp, ctypes.c_int, ctypes.c_uint64)

OBS_DIM = lib.fh_obs_dim()
NUM_ACTIONS = lib.fh_num_actions()
INFO_DIM = lib.fh_info_dim()
DESC_DIM = lib.fh_desc_dim()
SNAP_DIM = lib.fh_snap_dim()
MAX_CANDS = lib.fh_max_cands()
GAME_BYTES = lib.fh_game_bytes()
PHASE_OFFSET = lib.fh_phase_offset()
_d = np.zeros(14, np.int32)
lib.fh_dims(_d.ctypes.data_as(_i32p))
(N_SPACES, F_SPACE, MAXP, F_PLAYER, F_GLOBAL, N_BID, A_BID, A_BUILD, A_SELL, A_MORT, A_UNMORT, N_PROPS,
 N_STREETS, NUM_PHASES) = (int(x) for x in _d)
A_END, A_ROLL_JAIL, A_PAY_JAIL, A_PASS_JAIL, A_BUY, A_DECLINE = range(6)
SPACE_BLOCK = N_SPACES * F_SPACE
PLAYER_BLOCK = MAXP * F_PLAYER
GLOBAL_OFFSET = SPACE_BLOCK + PLAYER_BLOCK
assert GLOBAL_OFFSET + F_GLOBAL == OBS_DIM

PHASES = ["roll", "jail", "jail_roll", "buy", "auction", "card", "raise", "trade", "respond", "manage", "over"]
PH = {name: i for i, name in enumerate(PHASES)}
DK_OVER, DK_POLICY, DK_TRADE, DK_RESPOND = 0, 1, 2, 3
BOTS = {"random": 0, "eager": 1, "saver": 2, "shark": 3}


def parse_phase(game_bytes: np.ndarray) -> int:
    """Phase of a game given as raw bytes."""
    return int(game_bytes[PHASE_OFFSET].view(np.int8))


def bot_ctrl(name: str) -> int:
    """Controller code for a scripted bot seat."""
    return -1 - BOTS[name]


def _parse_layout(text: str) -> dict[str, dict[str, slice]]:
    blocks = {}
    for block in text.split(";"):
        name, items = block.split("=")
        fields, off = {}, 0
        for item in items.split(","):
            key, n = item.split(":")
            fields[key] = slice(off, off + int(n))
            off += int(n)
        blocks[name] = fields
    return blocks


LAYOUT = _parse_layout(lib.fh_feature_layout().decode())
assert LAYOUT["space"]["houses_scalar"].stop == F_SPACE
assert LAYOUT["player"]["style"].stop == F_PLAYER
assert LAYOUT["global"]["me_jail"].stop == F_GLOBAL


def tables() -> dict[str, np.ndarray]:
    out = {k: np.zeros(N_SPACES, np.int32) for k in ("kind", "group", "price", "house_cost", "tax")}
    rents = np.zeros(N_SPACES * 6, np.int32)
    stat = np.zeros(N_SPACES, np.float32)
    lib.fh_tables(*(out[k].ctypes.data_as(_i32p) for k in ("kind", "group", "price", "house_cost")),
                  rents.ctypes.data_as(_i32p), out["tax"].ctypes.data_as(_i32p), stat.ctypes.data_as(_f32p))
    out["rents"] = rents.reshape(N_SPACES, 6)
    out["stat_land"] = stat
    return out


def bid_amount(pos: int, level: int) -> int:
    return lib.fh_bid_amount(pos, level)


def _p(a: np.ndarray, t):
    return a.ctypes.data_as(t)


class VecEnv:
    """Many games stepped in parallel by C++ threads."""

    def __init__(self, n: int, threads: int = 6):
        self.n = n
        self.ptr = lib.venv_create(n, threads)
        self._info = np.zeros((n, INFO_DIM), np.int32)

    def __del__(self):
        if getattr(self, "ptr", None):
            lib.venv_free(self.ptr)
            self.ptr = None

    def reset(self, idx, np_players, ctrl, seeds, round_cap: int = 200, trades: bool = True):
        idx = np.ascontiguousarray(idx, np.int32)
        npl = np.ascontiguousarray(np_players, np.int32)
        ctrl = np.ascontiguousarray(ctrl, np.int32).reshape(len(idx), MAXP)
        seeds = np.ascontiguousarray(seeds, np.uint64)
        lib.venv_reset(self.ptr, len(idx), _p(idx, _i32p), _p(npl, _i32p), _p(ctrl, _i32p), _p(seeds, _u64p),
                       round_cap, int(trades))

    def step(self, idx, act):
        idx = np.ascontiguousarray(idx, np.int32)
        act = np.ascontiguousarray(act, np.int32)
        if len(idx):
            lib.venv_step(self.ptr, len(idx), _p(idx, _i32p), _p(act, _i32p))

    def info(self) -> np.ndarray:
        lib.venv_info(self.ptr, _p(self._info, _i32p))
        return self._info

    def obs(self, idx, mask: bool = True):
        idx = np.ascontiguousarray(idx, np.int32)
        o = np.empty((len(idx), OBS_DIM), np.float32)
        m = np.empty((len(idx), NUM_ACTIONS), np.uint8) if mask else None
        if len(idx):
            lib.venv_obs(self.ptr, len(idx), _p(idx, _i32p), _p(o, _f32p), _p(m, _u8p) if mask else None)
        return (o, m.astype(bool)) if mask else o

    def obs_seat(self, idx, seats):
        idx = np.ascontiguousarray(idx, np.int32)
        seats = np.ascontiguousarray(seats, np.int32)
        o = np.empty((len(idx), OBS_DIM), np.float32)
        if len(idx):
            lib.venv_obs_seat(self.ptr, len(idx), _p(idx, _i32p), _p(seats, _i32p), _p(o, _f32p))
        return o

    def obs_other(self, idx, rng: np.random.Generator):
        """Each env's position from a random living seat other than the decider: (obs, seats)."""
        idx = np.ascontiguousarray(idx, np.int32)
        rnd = rng.integers(0, 2**63, len(idx), dtype=np.uint64)
        o = np.empty((len(idx), OBS_DIM), np.float32)
        seats = np.zeros(len(idx), np.int32)
        if len(idx):
            lib.venv_obs_other(self.ptr, len(idx), _p(idx, _i32p), _p(rnd, _u64p), _p(o, _f32p), _p(seats, _i32p))
        return o, seats

    def trade_obs(self, idx):
        """Returns (counts, offsets, obs, desc): per env, a no-trade row then one row per candidate."""
        idx = np.ascontiguousarray(idx, np.int32)
        counts = np.zeros(len(idx), np.int32)
        lib.venv_trade_counts(self.ptr, len(idx), _p(idx, _i32p), _p(counts, _i32p))
        offsets = np.concatenate([[0], np.cumsum(counts + 1)[:-1]]).astype(np.int32)
        obs = np.empty((int((counts + 1).sum()), OBS_DIM), np.float32)
        desc = np.empty((int(counts.sum()), DESC_DIM), np.int32)
        if len(idx):
            lib.venv_trade_obs(self.ptr, len(idx), _p(idx, _i32p), _p(offsets, _i32p), _p(obs, _f32p),
                               _p(desc, _i32p))
        return counts, offsets, obs, desc

    def respond_obs(self, idx):
        idx = np.ascontiguousarray(idx, np.int32)
        o = np.empty((2 * len(idx), OBS_DIM), np.float32)
        if len(idx):
            lib.venv_respond_obs(self.ptr, len(idx), _p(idx, _i32p), _p(o, _f32p))
        return o

    def offer(self, i: int) -> np.ndarray:
        out = np.zeros(5, np.int32)
        lib.venv_offer(self.ptr, i, _p(out, _i32p))
        return out

    def final(self, idx) -> np.ndarray:
        idx = np.ascontiguousarray(idx, np.int32)
        out = np.zeros((len(idx), MAXP, 4), np.int32)
        if len(idx):
            lib.venv_final(self.ptr, len(idx), _p(idx, _i32p), _p(out, _i32p))
        return out

    def snapshot(self, i: int) -> np.ndarray:
        out = np.zeros(SNAP_DIM, np.int32)
        lib.venv_snapshot(self.ptr, i, _p(out, _i32p))
        return out

    def get_bytes(self, i: int) -> np.ndarray:
        out = np.zeros(GAME_BYTES, np.uint8)
        lib.venv_get_bytes(self.ptr, i, _p(out, _u8p))
        return out

    def set_bytes(self, i: int, data: np.ndarray):
        data = np.ascontiguousarray(data, np.uint8)
        lib.venv_set_bytes(self.ptr, i, _p(data, _u8p))

    def set_ctrl(self, i: int, ctrl):
        c = np.ascontiguousarray(ctrl, np.int32)
        lib.venv_set_ctrl(self.ptr, i, _p(c, _i32p))

    def advance(self, idx):
        idx = np.ascontiguousarray(idx, np.int32)
        lib.venv_advance(self.ptr, len(idx), _p(idx, _i32p))

    def show_styles(self, on: bool):
        """Whether games reset from now on tell the players which seats are scripted bots (default on)."""
        lib.venv_show_styles(self.ptr, int(on))


class Game:
    """One game, for search roots, tests and analysis."""

    def __init__(self, n_players: int = 4, seed: int = 0, round_cap: int = 200, trades: bool = True,
                 _ptr=None):
        self.ptr = _ptr or lib.game_new(n_players, seed, round_cap, int(trades))

    def __del__(self):
        if getattr(self, "ptr", None):
            lib.game_free(self.ptr)
            self.ptr = None

    def clone(self) -> "Game":
        g = Game(_ptr=lib.game_new(2, 0, 1, 0))
        lib.game_copy(g.ptr, self.ptr)
        return g

    def get_bytes(self) -> np.ndarray:
        out = np.zeros(GAME_BYTES, np.uint8)
        lib.game_get_bytes(self.ptr, _p(out, _u8p))
        return out

    def set_bytes(self, data: np.ndarray):
        data = np.ascontiguousarray(data, np.uint8)
        lib.game_set_bytes(self.ptr, _p(data, _u8p))

    @classmethod
    def from_bytes(cls, data: np.ndarray) -> "Game":
        g = cls(2, 0, 1, False)
        g.set_bytes(data)
        return g

    phase = property(lambda self: lib.game_phase(self.ptr))
    decider = property(lambda self: lib.game_decider(self.ptr))
    kind = property(lambda self: lib.game_kind(self.ptr))
    is_chance = property(lambda self: bool(lib.game_is_chance(self.ptr)))
    winner = property(lambda self: lib.game_winner(self.ptr))

    def obs(self, me: int) -> np.ndarray:
        o = np.empty(OBS_DIM, np.float32)
        lib.game_obs(self.ptr, me, _p(o, _f32p))
        return o

    def legal(self) -> np.ndarray:
        m = np.zeros(NUM_ACTIONS, np.uint8)
        lib.game_legal(self.ptr, _p(m, _u8p))
        return m.astype(bool)

    def apply(self, a: int):
        lib.game_apply(self.ptr, int(a))

    def outcomes(self):
        code = np.zeros(32, np.int32)
        prob = np.zeros(32, np.float64)
        n = lib.game_outcomes(self.ptr, _p(code, _i32p), _p(prob, _f64p))
        return code[:n], prob[:n]

    def apply_outcome(self, code: int):
        lib.game_apply_outcome(self.ptr, int(code))

    def net_worth(self, seat: int) -> int:
        return lib.game_net_worth(self.ptr, seat)

    def trades(self) -> np.ndarray:
        d = np.zeros((MAX_CANDS, DESC_DIM), np.int32)
        n = lib.game_trades(self.ptr, _p(d, _i32p))
        return d[:n]

    def trade_choice(self, k: int):
        lib.game_trade_choice(self.ptr, int(k))

    def bot_action(self, bot: str, seed: int = 0) -> int:
        return lib.game_bot_action(self.ptr, BOTS[bot], seed)

    def snapshot(self) -> np.ndarray:
        out = np.zeros(SNAP_DIM, np.int32)
        lib.game_snapshot(self.ptr, _p(out, _i32p))
        return out

    # test hooks: set or read single fields to build positions by hand
    FIELDS = ["owner", "houses", "mortgaged", "cash", "pos", "cur", "phase", "in_jail", "bank_houses",
              "bank_hotels", "last_roll", "alive", "jail_turns", "doubles", "passes", "reroll", "round"]

    def set(self, field: str, i: int, v: int):
        lib.game_debug_set(self.ptr, self.FIELDS.index(field), int(i), int(v))

    def get(self, field: str, i: int = 0) -> int:
        return lib.game_debug_get(self.ptr, self.FIELDS.index(field), int(i))

    def rent(self, pos: int, dice: int = 7, mode: int = 0) -> int:
        return lib.game_rent(self.ptr, pos, dice, mode)

    def value_obs(self) -> tuple[np.ndarray, int]:
        """Observation to value this (non-chance) state with, and the seat it is relative to."""
        o = np.empty(OBS_DIM, np.float32)
        d = lib.game_value_obs(self.ptr, _p(o, _f32p))
        return o, d


def parse_snapshot(s: np.ndarray) -> dict:
    """Readable view of a snapshot row."""
    pl = s[32:32 + MAXP * 8].reshape(MAXP, 8)
    sp = s[32 + MAXP * 8:].reshape(N_SPACES, 3)
    return dict(np=int(s[0]), cur=int(s[1]), phase=PHASES[s[2]], round=int(s[3]), turn=int(s[4]),
                winner=int(s[5]), by_cap=bool(s[6]), last_roll=int(s[7]), doubles=int(s[8]),
                bank_houses=int(s[9]), bank_hotels=int(s[10]), auc_prop=int(s[11]), trades=int(s[12]),
                debtor=int(s[13]), debt=int(s[14]), offer=dict(proposer=int(s[15]), partner=int(s[16]),
                cash=int(s[17]), give=int(s[18]), get=int(s[19])), deck_left=(int(s[20]), int(s[21])),
                card_deck=int(s[22]), decider=int(s[23]),
                cash=pl[:, 0].copy(), pos=pl[:, 1].copy(), alive=pl[:, 2].copy(), in_jail=pl[:, 3].copy(),
                jail_turns=pl[:, 4].copy(), passes=pl[:, 5].copy(), worth=pl[:, 6].copy(), liquid=pl[:, 7].copy(),
                owner=sp[:, 0].copy(), houses=sp[:, 1].copy(),
                mortgaged=sp[:, 2].copy())
