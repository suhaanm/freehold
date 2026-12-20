"""The network: a small transformer over the board's spaces, the players and the game.

Tokens: 1 game token, 4 player tokens (relative seats; empty seats are masked out), 40 space tokens.
Every layer lets every token attend to every other, plus a learned bias for each pair of tokens per
head. The board never changes shape, so that bias can learn the board's wiring directly: which spaces a
roll reaches, which spaces share a district, which player sits next.

Outputs:
  logits - one score per action: game-level actions from the game token, building and mortgage actions
           from the token of the space they act on
  win    - a probability for each seat of winning the game (softmax over seats still alive)
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from . import board as B
from . import engine as E

NS, NP = E.N_SPACES, E.MAXP
N_TOKENS = 1 + NP + NS
N_GLOBAL_ACTIONS = E.A_BUILD  # end, jail x3, buy, decline, bids
STREET_POS = np.array(B.STREETS, np.int32)
PROP_POS = np.array(B.PROPERTIES, np.int32)
L_PLAYER = E.LAYOUT["player"]


def static_space_features() -> np.ndarray:
    """Fixed facts about each space: kind, district, price, building cost, rents, tax, landing rate."""
    t = E.tables()
    f = np.zeros((NS, 30), np.float32)
    for x in range(NS):
        f[x, t["kind"][x]] = 1
        if t["group"][x] >= 0:
            f[x, 10 + t["group"][x]] = 1
        f[x, 20] = t["price"][x] / 400
        f[x, 21] = t["house_cost"][x] / 200
        f[x, 22:28] = t["rents"][x] / 1000
        f[x, 28] = t["tax"][x] / 200
        f[x, 29] = t["stat_land"][x] * 10
    for x in B.LINES:
        f[x, 22:27] = np.array(B.LINE_RENT) / 1000
    for x in B.UTILS:
        f[x, 22:25] = np.array(B.UTIL_MULT) * 7 / 1000
    return f


STATIC = static_space_features()


@dataclass
class NetConfig:
    dim: int = 96
    heads: int = 4
    layers: int = 4
    mlp: int = 192


def split_obs(obs: mx.array):
    b = obs.shape[0]
    sp = obs[:, :E.SPACE_BLOCK].reshape(b, NS, E.F_SPACE)
    pl = obs[:, E.SPACE_BLOCK:E.GLOBAL_OFFSET].reshape(b, NP, E.F_PLAYER)
    gl = obs[:, E.GLOBAL_OFFSET:]
    return sp, pl, gl


class Block(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        d = cfg.dim
        self.heads = cfg.heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, cfg.mlp)
        self.fc2 = nn.Linear(cfg.mlp, d)
        self.bias = mx.zeros((cfg.heads, N_TOKENS, N_TOKENS))
        # Output layers start at zero, so each block starts as the identity.
        self.proj.weight = mx.zeros_like(self.proj.weight)
        self.fc2.weight = mx.zeros_like(self.fc2.weight)

    def __call__(self, x, key_mask):
        b, t, d = x.shape
        h = self.heads
        q, k, v = mx.split(self.qkv(self.ln1(x)), 3, axis=-1)
        q = q.reshape(b, t, h, d // h).transpose(0, 2, 1, 3)
        k = k.reshape(b, t, h, d // h).transpose(0, 2, 1, 3)
        v = v.reshape(b, t, h, d // h).transpose(0, 2, 1, 3)
        mask = self.bias[None] + key_mask[:, None, None, :]
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=(d // h) ** -0.5, mask=mask.astype(q.dtype))
        x = x + self.proj(a.transpose(0, 2, 1, 3).reshape(b, t, d))
        return x + self.fc2(nn.gelu(self.fc1(self.ln2(x))))


class Net(nn.Module):
    def __init__(self, cfg: NetConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or NetConfig()
        d = cfg.dim
        self.static = mx.array(STATIC)
        self.space_in = nn.Linear(E.F_SPACE + STATIC.shape[1], d)
        self.space_pos = mx.zeros((NS, d))
        self.player_in = nn.Linear(E.F_PLAYER, d)
        self.global_in = nn.Linear(E.F_GLOBAL, d)
        self.blocks = [Block(cfg) for _ in range(cfg.layers)]
        self.ln_f = nn.LayerNorm(d)
        self.space_head = nn.Linear(d, 4)  # build, sell, mortgage, lift mortgage
        self.global_head1 = nn.Linear(2 * d, d)
        self.global_head2 = nn.Linear(d, N_GLOBAL_ACTIONS)
        self.value_head1 = nn.Linear(2 * d, d)
        self.value_head2 = nn.Linear(d, 1)
        # Start out preferring to end the turn, so early games are not spent shuffling mortgages.
        b = np.zeros(N_GLOBAL_ACTIONS, np.float32)
        b[E.A_END] = 2.0
        self.global_head2.bias = mx.array(b)
        self.street_pos = mx.array(STREET_POS)
        self.prop_pos = mx.array(PROP_POS)
        self.freeze(keys=["static", "street_pos", "prop_pos"], recurse=False)

    def __call__(self, obs: mx.array):
        sp, pl, gl = split_obs(obs)
        b = obs.shape[0]
        present = pl[:, :, L_PLAYER["present"].start]
        alive = pl[:, :, L_PLAYER["alive"].start]
        xs = self.space_in(mx.concatenate([sp, mx.broadcast_to(self.static, (b, NS, STATIC.shape[1]))], -1))
        xs = xs + self.space_pos
        xp = self.player_in(pl)
        xg = self.global_in(gl)[:, None]
        x = mx.concatenate([xg, xp, xs], axis=1)
        key_mask = mx.concatenate([mx.ones((b, 1)), present, mx.ones((b, NS))], axis=1)
        key_mask = mx.where(key_mask > 0, 0.0, -1e9)
        for blk in self.blocks:
            x = blk(x, key_mask)
        x = self.ln_f(x)
        g, p, s = x[:, 0], x[:, 1:1 + NP], x[:, 1 + NP:]
        sh = self.space_head(s)  # (b, 40, 4)
        pooled = mx.concatenate([g, s.mean(axis=1)], -1)
        gl_logits = self.global_head2(nn.gelu(self.global_head1(pooled)))
        logits = mx.concatenate([
            gl_logits,
            sh[:, self.street_pos, 0], sh[:, self.street_pos, 1],
            sh[:, self.prop_pos, 2], sh[:, self.prop_pos, 3],
        ], axis=-1)
        pv = mx.concatenate([p, mx.broadcast_to(g[:, None], p.shape)], -1)
        v_logits = self.value_head2(nn.gelu(self.value_head1(pv)))[..., 0]
        v_logits = mx.where(alive > 0, v_logits, -1e9)
        return logits, v_logits

    def num_params(self) -> int:
        return sum(v.size for _, v in tree_flatten(self.trainable_parameters()))


def masked_logits(logits: mx.array, mask: mx.array) -> mx.array:
    return mx.where(mask, logits, mx.array(-1e9, logits.dtype))


def save(net: Net, path: str, extra: dict | None = None):
    net.save_weights(path)
    with open(path + ".json", "w") as f:
        json.dump({"config": asdict(net.cfg), **(extra or {})}, f, indent=1)


def load_into(net: Net, path: str):
    """Load weights, zero-padding input layers saved before the engine gained features (the seat-style
    features of the player tokens): such a network ignores the new inputs and plays exactly as before."""
    w = dict(mx.load(path).items())
    want = dict(tree_flatten(net.parameters()))
    for k, v in w.items():
        if k in want and v.ndim == 2 and v.shape[0] == want[k].shape[0] and v.shape[1] < want[k].shape[1]:
            w[k] = mx.concatenate([v, mx.zeros((v.shape[0], want[k].shape[1] - v.shape[1]), v.dtype)], axis=1)
    net.load_weights(list(w.items()))
    mx.eval(net.parameters())


def load(path: str) -> Net:
    with open(path + ".json") as f:
        meta = json.load(f)
    net = Net(NetConfig(**meta["config"]))
    load_into(net, path)
    return net
