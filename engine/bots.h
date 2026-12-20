// Scripted players: the benchmark ladder.
//   random - a uniformly random legal action
//   eager  - buys everything, builds whenever it can, accepts any trade that looks good for itself
//   saver  - keeps a large cash cushion, never trades
//   shark  - values completion and blocking, keeps a reserve sized to the danger ahead, builds toward
//            three houses on its best district first, sits in the Lockup late in the game, and trades
//            completion deals priced by a heuristic net worth.
#pragma once
#include <vector>

#include "game.h"
#include "trades.h"

constexpr int BOT_RANDOM = 0, BOT_EAGER = 1, BOT_SAVER = 2, BOT_SHARK = 3, NUM_BOTS = 4;

// Largest bill (rent plus tax) the player could face on its next move.
inline int danger(const Game& g, int p) {
  const float* L = &LAND1[g.P[p].pos * N_SPACES];
  int worst = 0;
  for (int x = 0; x < N_SPACES; x++) {
    if (L[x] < 0.02f) continue;
    int due = SPACE_TAX[x];
    if (is_prop(x) && g.owner[x] >= 0 && g.owner[x] != p) due += rent_now(g, x);
    worst = std::max(worst, due);
  }
  return worst;
}

inline bool late_game(const Game& g, int p) {
  for (int i = 0; i < N_STREETS; i++) {
    int pos = STREET_POS[i];
    if (g.owner[pos] >= 0 && g.owner[pos] != p && g.houses[pos] >= 3) return true;
  }
  return false;
}

// What a deed is worth to p if p acquires it.
inline double acquire_value(const Game& g, int pos, int p) {
  int grp = SPACE_GROUP[pos], size = GROUP_SIZE[grp];
  double price = SPACE_PRICE[pos];
  int mine = owned_in_group(g, grp, p);
  double mult = 1.0;
  if (grp == G_LINE) mult = 1.0 + 0.25 * mine;
  else if (grp == G_UTIL) mult = mine ? 1.2 : 0.9;
  else if (mine == size - 1) mult = 2.4;
  else if (mine > 0) mult = 1.35;
  if (grp < G_LINE) {
    for (int q = 0; q < g.np; q++)
      if (q != p && g.P[q].alive && owned_in_group(g, grp, q) == size - 1) mult = std::max(mult, 1.5);
  }
  if (g.round < 8) mult *= 1.1;
  return price * mult;
}

// Heuristic net worth that prices district structure.
inline double heuristic_worth(const Game& g, int p) {
  double v = g.P[p].cash;
  for (int i = 0; i < N_PROPS; i++) {
    int pos = PROP_POS[i];
    if (g.owner[pos] != p) continue;
    int grp = SPACE_GROUP[pos], size = GROUP_SIZE[grp], mine = owned_in_group(g, grp, p);
    double price = SPACE_PRICE[pos], w;
    if (grp == G_LINE) w = price * (1 + 0.35 * (mine - 1));
    else if (grp == G_UTIL) w = price * (mine == 2 ? 1.25 : 1.0);
    else if (mine == size) w = price * (2.4 + 0.1 * grp);
    else w = price * (1 + 0.35 * (mine - 1) / std::max(1, size - 1));
    w += g.houses[pos] * SPACE_HOUSE_COST[pos] * 1.15;
    if (g.mortgaged[pos]) w -= price * 0.55;
    v += w;
  }
  return v;
}

inline void trade_deltas(const Game& g, const Trade& t, double& da, double& db) {
  Game h = g;
  double a0 = heuristic_worth(h, t.proposer), b0 = heuristic_worth(h, t.partner);
  apply_trade(h, t);
  da = heuristic_worth(h, t.proposer) - a0;
  db = heuristic_worth(h, t.partner) - b0;
}

// Does a bot of this kind accept the standing offer?
inline bool bot_accepts(const Game& g, int kind) {
  if (kind == BOT_RANDOM || kind == BOT_SAVER) return false;
  double da, db;
  trade_deltas(g, g.offer, da, db);  // da: proposer, db: this bot
  if (kind == BOT_EAGER) return db > 0;
  return db > 20 && db >= 0.85 * da;
}

// The shark's proposal: the best deal for itself that a shark would also accept. -1 for none.
inline int bot_propose(const Game& g, int kind, const std::vector<Trade>& cands) {
  if (kind != BOT_SHARK) return -1;
  int best = -1;
  double bv = 30;
  for (int k = 0; k < (int)cands.size(); k++) {
    double da, db;
    trade_deltas(g, cands[k], da, db);
    if (db > 20 && db >= 0.85 * da && da > bv) bv = da, best = k;
  }
  return best;
}

inline int pick_random(const uint8_t* m, uint64_t& rng) {
  int n = 0;
  for (int a = 0; a < NUM_ACTIONS; a++) n += m[a];
  int k = rand_int(rng, n);
  for (int a = 0; a < NUM_ACTIONS; a++)
    if (m[a] && k-- == 0) return a;
  return A_END;
}

inline int highest_bid(const uint8_t* m, int pos, double cap) {
  int best = A_BID;
  for (int k = 1; k < N_BID; k++)
    if (m[A_BID + k] && bid_amount(pos, k) <= cap) best = A_BID + k;
  return best;
}

inline int bot_action(const Game& g, int kind, uint64_t& rng) {
  uint8_t m[NUM_ACTIONS];
  int n = legal_mask(g, m);
  if (n == 1)
    for (int a = 0; a < NUM_ACTIONS; a++)
      if (m[a]) return a;
  int p = decider(g);
  const Player& P = g.P[p];
  if (kind == BOT_RANDOM) {
    if (g.phase == PH_MANAGE && rand_unit(rng) < 0.6) return A_END;
    return pick_random(m, rng);
  }
  if (g.phase == PH_RAISE) {
    int a = -1;
    double bv = 1e18;
    for (int i = 0; i < N_PROPS; i++) {
      if (!m[A_MORT + i]) continue;
      int pos = PROP_POS[i], grp = SPACE_GROUP[pos];
      double v = acquire_value(g, pos, p);
      if (grp < N_DISTRICTS && owns_group(g, grp, p)) v += 5000;
      if (v < bv) bv = v, a = A_MORT + i;
    }
    for (int i = 0; i < N_STREETS; i++) {
      if (!m[A_SELL + i]) continue;
      int pos = STREET_POS[i];
      double v = 2000 + STREET_RENT[pos * 6 + g.houses[pos]] - STREET_RENT[pos * 6 + g.houses[pos] - 1];
      if (v < bv) bv = v, a = A_SELL + i;
    }
    return a >= 0 ? a : pick_random(m, rng);
  }
  int reserve = kind == BOT_SAVER ? 350 : kind == BOT_EAGER ? 0 : std::min(600, (int)(0.6 * danger(g, p)));
  switch (g.phase) {
    case PH_JAIL: {
      bool stay = kind == BOT_SAVER || (kind == BOT_SHARK && late_game(g, p));
      if (stay) return A_ROLL_JAIL;
      if (m[A_PASS_JAIL]) return A_PASS_JAIL;
      if (m[A_PAY_JAIL]) return A_PAY_JAIL;
      return A_ROLL_JAIL;
    }
    case PH_BUY: {
      int pos = P.pos, price = SPACE_PRICE[pos];
      if (!m[A_BUY]) return A_DECLINE;
      if (kind == BOT_EAGER) return A_BUY;
      if (P.cash - price >= reserve) return A_BUY;
      if (kind == BOT_SHARK && acquire_value(g, pos, p) >= 1.3 * price && P.cash >= price + 30) return A_BUY;
      return A_DECLINE;
    }
    case PH_AUCTION: {
      int pos = g.auc_prop;
      double cap = kind == BOT_EAGER ? SPACE_PRICE[pos]
                 : kind == BOT_SAVER ? std::min(0.85 * SPACE_PRICE[pos], P.cash - 350.0)
                                     : std::min(acquire_value(g, pos, p), P.cash - 0.5 * reserve);
      return highest_bid(m, pos, cap);
    }
    case PH_MANAGE: {
      int build_reserve = kind == BOT_SAVER ? 450 : reserve;
      int best = -1;
      double bv = -1;
      for (int i = 0; i < N_STREETS; i++) {
        if (!m[A_BUILD + i]) continue;
        int pos = STREET_POS[i], h = g.houses[pos], cost = SPACE_HOUSE_COST[pos];
        if (P.cash - cost < build_reserve) continue;
        double gain = (STREET_RENT[pos * 6 + h + 1] - STREET_RENT[pos * 6 + h]) * STAT_LAND[pos] / cost;
        if (kind == BOT_SHARK && h < 3) gain *= 3;  // finish three houses everywhere first
        if (gain > bv) bv = gain, best = A_BUILD + i;
      }
      if (best >= 0) return best;
      int unm_reserve = kind == BOT_SAVER ? 600 : kind == BOT_EAGER ? 0 : reserve + 250;
      for (int i = 0; i < N_PROPS; i++) {
        if (!m[A_UNMORT + i]) continue;
        int pos = PROP_POS[i], grp = SPACE_GROUP[pos];
        bool key = grp < N_DISTRICTS && owns_group(g, grp, p);
        int need = key && kind == BOT_SHARK ? reserve : unm_reserve;
        if (P.cash - unmort_cost(pos) >= need) return A_UNMORT + i;
      }
      return A_END;
    }
    default:
      return pick_random(m, rng);
  }
}
