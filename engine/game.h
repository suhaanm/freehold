// Freehold rules engine: state, chance events and decisions.
//
// A game is a state machine. Every state is one of three kinds:
//   chance   - dice to roll or a card to draw (PH_ROLL, PH_JAIL_ROLL, PH_CARD)
//   decision - a player must choose (PH_JAIL, PH_BUY, PH_AUCTION, PH_RAISE, PH_MANAGE, PH_TRADE, PH_RESPOND)
//   over     - someone won
// Everything between them is deterministic and runs inside apply_action / apply_outcome. Search and luck
// accounting use the chance interface (chance_outcomes / apply_outcome) to branch on exact probabilities.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "tables.h"

constexpr int MAXP = 4;

enum Phase : int8_t {
  PH_ROLL = 0,       // chance: dice for a normal move
  PH_JAIL = 1,       // decision (cur): try for doubles, pay the fine, or use a release pass
  PH_JAIL_ROLL = 2,  // chance: dice while in the Lockup
  PH_BUY = 3,        // decision (cur): buy the deed or send it to auction
  PH_AUCTION = 4,    // decision (bidder): sealed bid
  PH_CARD = 5,       // chance: next card of deck `card_deck`
  PH_RAISE = 6,      // decision (debtor): sell buildings or mortgage until the debt is covered
  PH_TRADE = 7,      // decision (cur): propose one trade, or none
  PH_RESPOND = 8,    // decision (partner): accept or reject the proposal
  PH_MANAGE = 9,     // decision (cur): build, sell, mortgage, lift mortgages, end
  PH_OVER = 10,
};
constexpr int NUM_PHASES = 11;

// Policy actions. Trades are not in this list: they are chosen from generated candidates (trades.h).
constexpr int N_BID = 17;
constexpr int A_END = 0, A_ROLL_JAIL = 1, A_PAY_JAIL = 2, A_PASS_JAIL = 3, A_BUY = 4, A_DECLINE = 5;
constexpr int A_BID = 6;                          // N_BID levels, level 0 = no bid
constexpr int A_BUILD = A_BID + N_BID;            // one per street (22)
constexpr int A_SELL = A_BUILD + N_STREETS;       // one per street (22)
constexpr int A_MORT = A_SELL + N_STREETS;        // one per deed (28)
constexpr int A_UNMORT = A_MORT + N_PROPS;        // one per deed (28)
constexpr int NUM_ACTIONS = A_UNMORT + N_PROPS;   // 123
static const float BID_MULT[N_BID] = {0.f, 0.1f, 0.25f, 0.4f, 0.55f, 0.7f, 0.8f, 0.9f, 1.0f,
                                      1.1f, 1.2f, 1.35f, 1.5f, 1.75f, 2.0f, 2.5f, 3.0f};

constexpr int MANAGE_CAP = 16;   // most management actions in one turn
constexpr int N_ROLL_OUTCOMES = 15;
static const int8_t ROLL_SUM[N_ROLL_OUTCOMES] = {2, 3, 4, 4, 5, 6, 6, 7, 8, 8, 9, 10, 10, 11, 12};
static const int8_t ROLL_DBL[N_ROLL_OUTCOMES] = {1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1};
static const int8_t ROLL_W36[N_ROLL_OUTCOMES] = {1, 2, 1, 2, 4, 1, 4, 6, 1, 4, 4, 1, 2, 2, 1};

enum Resume : int8_t { R_MANAGE = 0, R_JAIL_MOVE = 1 };
enum RentMode : int8_t { RM_NORMAL = 0, RM_LINE_DOUBLE = 1, RM_UTIL_TEN = 2 };

inline uint64_t next_u64(uint64_t& s) {
  s += 0x9E3779B97F4A7C15ull;
  uint64_t z = s;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
inline int rand_int(uint64_t& s, int n) { return (int)((next_u64(s) >> 33) % (uint64_t)n); }
inline double rand_unit(uint64_t& s) { return (next_u64(s) >> 11) * (1.0 / 9007199254740992.0); }

struct Player {
  int32_t cash;
  int8_t pos, alive, in_jail, jail_turns, passes, pad[3];
};

struct Debt {
  int8_t debtor, creditor;  // creditor -1 = bank
  int32_t amount;
};

struct Trade {
  int8_t proposer, partner;
  uint32_t give;  // deeds (bits over PROP index) moving proposer -> partner
  uint32_t get;   // deeds moving partner -> proposer
  int32_t cash;   // cash moving proposer -> partner (negative: partner pays)
};

struct Rejected {
  int8_t proposer, partner;
  uint32_t give, get;
  int32_t turn;
};

struct Game {
  int8_t np, cur, phase, doubles, reroll, last_roll, card_deck, rent_mode;
  int8_t resume, pending_move, traded, manage_steps, n_debts, winner, by_cap, trades_on;
  int16_t round, round_cap;
  int32_t turn;
  Player P[MAXP];
  int8_t owner[N_SPACES], houses[N_SPACES], mortgaged[N_SPACES];
  int8_t bank_houses, bank_hotels;
  uint16_t deck_left[2];
  int8_t pass_holder[2];
  // auction
  int8_t auc_prop, auc_i, auc_n, auc_order[MAXP];
  int16_t auc_bid[MAXP];
  Debt debts[8];
  Trade offer;
  Rejected rejected[8];
  int8_t n_rejected;
  uint32_t mort_turn, sold_turn;  // deeds mortgaged / districts sold in this turn (anti-churn)
  uint32_t built_turn;            // districts built on this turn
  int32_t stat_trades, stat_auctions, stat_bankrupt_order;
  int8_t elim_order[MAXP];
  int8_t style[MAXP];  // who sits in each seat, as the other players see it: 0 unknown, 1+ a scripted bot
  uint64_t trade_sig[MAXP];     // candidate structures at each player's last trade window
  int32_t trade_sig_turn[MAXP]; // when that window was opened with no proposal
};

// ------------------------------------------------------------------------------------------ helpers

inline bool is_prop(int pos) { return PROP_INDEX[pos] >= 0; }
inline int mort_value(int pos) { return SPACE_PRICE[pos] / 2; }
inline int interest(int pos) { return (mort_value(pos) + 9) / 10; }
inline int unmort_cost(int pos) { return mort_value(pos) + interest(pos); }
inline const int8_t* group_members(int g) { return &GROUP_MEMBERS[g * 4]; }

inline int count_alive(const Game& g) {
  int n = 0;
  for (int p = 0; p < g.np; p++) n += g.P[p].alive;
  return n;
}

inline int owned_in_group(const Game& g, int grp, int p) {
  int n = 0;
  const int8_t* m = group_members(grp);
  for (int k = 0; k < GROUP_SIZE[grp]; k++) n += g.owner[m[k]] == p;
  return n;
}

inline bool owns_group(const Game& g, int grp, int p) { return owned_in_group(g, grp, p) == GROUP_SIZE[grp]; }

inline int group_buildings(const Game& g, int grp) {
  int n = 0;
  const int8_t* m = group_members(grp);
  for (int k = 0; k < GROUP_SIZE[grp]; k++) n += g.houses[m[k]];
  return n;
}

inline bool group_has_mortgage(const Game& g, int grp) {
  const int8_t* m = group_members(grp);
  for (int k = 0; k < GROUP_SIZE[grp]; k++)
    if (g.mortgaged[m[k]]) return true;
  return false;
}

inline int group_min_houses(const Game& g, int grp) {
  int v = 9;
  const int8_t* m = group_members(grp);
  for (int k = 0; k < GROUP_SIZE[grp]; k++) v = std::min<int>(v, g.houses[m[k]]);
  return v;
}

inline int group_max_houses(const Game& g, int grp) {
  int v = 0;
  const int8_t* m = group_members(grp);
  for (int k = 0; k < GROUP_SIZE[grp]; k++) v = std::max<int>(v, g.houses[m[k]]);
  return v;
}

inline int bid_amount(int pos, int level) {
  int price = SPACE_PRICE[pos], prev = 0;
  for (int k = 1; k <= level; k++) {
    int a = (int)(5 * std::lround(BID_MULT[k] * price / 5.0));
    prev = std::max(a, prev + 5);
  }
  return prev;
}

// Rent a non-owner pays on landing at pos, given the dice total that brought them there.
inline int rent_at(const Game& g, int pos, int dice, int mode) {
  int o = g.owner[pos];
  if (o < 0 || g.mortgaged[pos]) return 0;
  int kind = SPACE_KIND[pos];
  if (kind == 0) {
    int h = g.houses[pos];
    if (h > 0) return STREET_RENT[pos * 6 + h];
    int base = STREET_RENT[pos * 6];
    return owns_group(g, SPACE_GROUP[pos], o) ? 2 * base : base;
  }
  if (kind == 1) {
    int n = owned_in_group(g, G_LINE, o);
    return LINE_RENT[n] * (mode == RM_LINE_DOUBLE ? 2 : 1);
  }
  int n = owned_in_group(g, G_UTIL, o);
  return dice * (mode == RM_UTIL_TEN ? 10 : UTIL_MULT[n]);
}

// Rent for the features: utilities use the average dice total.
inline int rent_now(const Game& g, int pos) { return rent_at(g, pos, 7, RM_NORMAL); }

inline int net_worth(const Game& g, int p) {
  int v = g.P[p].cash;
  for (int i = 0; i < N_PROPS; i++) {
    int pos = PROP_POS[i];
    if (g.owner[pos] != p) continue;
    v += g.mortgaged[pos] ? SPACE_PRICE[pos] - mort_value(pos) : SPACE_PRICE[pos];
    v += g.houses[pos] * SPACE_HOUSE_COST[pos];
  }
  return v;
}

// Cash a player could raise by selling every building and mortgaging every deed.
inline int liquidation(const Game& g, int p) {
  int v = g.P[p].cash;
  for (int i = 0; i < N_PROPS; i++) {
    int pos = PROP_POS[i];
    if (g.owner[pos] != p) continue;
    v += g.houses[pos] * SPACE_HOUSE_COST[pos] / 2;
    if (!g.mortgaged[pos]) v += mort_value(pos);
  }
  return v;
}

inline int card_index_of_kind(int deck, int kind) {
  const int16_t* c = deck == 0 ? CARD_FORTUNE : CARD_CIVIC;
  for (int i = 0; i < N_CARDS; i++)
    if (c[i * 3] == kind) return i;
  return -1;
}
constexpr int C_MOVE_TO = 0, C_MOVE_BY = 1, C_NEAREST_LINE = 2, C_NEAREST_UTIL = 3, C_JAIL = 4, C_RELEASE = 5;
constexpr int C_CASH = 6, C_EACH = 7, C_REPAIRS = 8, C_CASH_PCT = 9;

// ------------------------------------------------------------------------------------------ setup

inline void reset_game(Game& g, int np, int round_cap, bool trades_on) {
  std::memset(&g, 0, sizeof(Game));
  g.np = (int8_t)np;
  g.round_cap = (int16_t)round_cap;
  g.trades_on = trades_on;
  for (int p = 0; p < np; p++) {
    g.P[p].cash = START_CASH;
    g.P[p].alive = 1;
  }
  for (int i = 0; i < N_SPACES; i++) g.owner[i] = -1;
  g.bank_houses = BANK_HOUSES;
  g.bank_hotels = BANK_HOTELS;
  g.deck_left[0] = g.deck_left[1] = 0xFFFF;
  g.pass_holder[0] = g.pass_holder[1] = -1;
  g.winner = -1;
  g.cur = 0;
  g.phase = PH_ROLL;
  for (int p = 0; p < MAXP; p++) g.elim_order[p] = -1;
}

// ------------------------------------------------------------------------------------------ flow

void settle(Game& g);
void land(Game& g, int p);
void next_turn(Game& g);

inline void finish_game(Game& g, int winner, bool by_cap) {
  g.winner = (int8_t)winner;
  g.by_cap = by_cap;
  g.phase = PH_OVER;
}

inline void end_by_cap(Game& g) {
  int best = -1, bw = -1;
  for (int p = 0; p < g.np; p++) {
    if (!g.P[p].alive) continue;
    int w = net_worth(g, p);
    if (w > bw) bw = w, best = p;
  }
  finish_game(g, best, true);
}

inline void start_turn(Game& g) {
  g.doubles = 0;
  g.reroll = 0;
  g.traded = 0;
  g.manage_steps = 0;
  g.mort_turn = g.sold_turn = g.built_turn = 0;
  g.rent_mode = RM_NORMAL;
  g.phase = g.P[g.cur].in_jail ? PH_JAIL : PH_ROLL;
}

inline void next_turn(Game& g) {
  if (g.phase == PH_OVER) return;
  if (count_alive(g) <= 1) {
    for (int p = 0; p < g.np; p++)
      if (g.P[p].alive) finish_game(g, p, false);
    return;
  }
  int c = g.cur;
  for (int k = 1; k <= g.np; k++) {
    int q = (c + k) % g.np;
    if (!g.P[q].alive) continue;
    if (q <= c) g.round++;
    g.cur = (int8_t)q;
    break;
  }
  g.turn++;
  if (g.round >= g.round_cap) {
    end_by_cap(g);
    return;
  }
  start_turn(g);
}

inline void send_to_jail(Game& g, int p) {
  g.P[p].pos = JAIL_POS;
  g.P[p].in_jail = 1;
  g.P[p].jail_turns = 0;
  g.reroll = 0;
}

inline void add_debt(Game& g, int debtor, int creditor, int amount) {
  if (amount <= 0) return;
  Debt& d = g.debts[g.n_debts++];
  d.debtor = (int8_t)debtor;
  d.creditor = (int8_t)creditor;
  d.amount = amount;
}

inline void return_pass(Game& g, int p) {
  for (int d = 0; d < 2; d++) {
    if (g.pass_holder[d] == p) {
      g.pass_holder[d] = -1;
      g.deck_left[d] |= (uint16_t)(1u << card_index_of_kind(d, C_RELEASE));
      g.P[p].passes--;
      return;
    }
  }
}

inline void bankrupt(Game& g, int d, int creditor) {
  Player& D = g.P[d];
  // Buildings go back to the bank at half price; the cash counts toward the debt.
  for (int i = 0; i < N_PROPS; i++) {
    int pos = PROP_POS[i];
    if (g.owner[pos] != d || g.houses[pos] == 0) continue;
    D.cash += g.houses[pos] * SPACE_HOUSE_COST[pos] / 2;
    if (g.houses[pos] == 5) g.bank_hotels++;
    else g.bank_houses += g.houses[pos];
    g.houses[pos] = 0;
  }
  if (creditor >= 0 && g.P[creditor].alive) {
    g.P[creditor].cash += D.cash;
    for (int i = 0; i < N_PROPS; i++) {
      int pos = PROP_POS[i];
      if (g.owner[pos] == d) g.owner[pos] = (int8_t)creditor;
    }
    for (int k = 0; k < 2; k++)
      if (g.pass_holder[k] == d) {
        g.pass_holder[k] = (int8_t)creditor;
        g.P[creditor].passes++;
      }
  } else {
    for (int i = 0; i < N_PROPS; i++) {
      int pos = PROP_POS[i];
      if (g.owner[pos] == d) {
        g.owner[pos] = -1;
        g.mortgaged[pos] = 0;
      }
    }
    while (D.passes > 0) return_pass(g, d);
  }
  D.cash = 0;
  D.passes = 0;
  D.alive = 0;
  D.in_jail = 0;
  g.elim_order[g.stat_bankrupt_order++] = (int8_t)d;
  // Drop any other debts this player still owed.
  int k = 0;
  for (int i = 0; i < g.n_debts; i++)
    if (g.debts[i].debtor != d || i == 0) g.debts[k++] = g.debts[i];
  g.n_debts = (int8_t)k;
}

inline void enter_post_move(Game& g) {
  if (!g.P[g.cur].alive) {
    next_turn(g);
    return;
  }
  g.phase = (g.trades_on && !g.traded && count_alive(g) > 2) ? PH_TRADE : PH_MANAGE;
  if (g.phase == PH_MANAGE) g.traded = 1;
}

inline void move_by(Game& g, int p, int k) {
  int np = g.P[p].pos + k;
  if (np >= N_SPACES) {
    np -= N_SPACES;
    g.P[p].cash += SALARY;
  } else if (np < 0) {
    np += N_SPACES;
  }
  g.P[p].pos = (int8_t)np;
}

inline void move_to(Game& g, int p, int dest) {
  int k = (dest - g.P[p].pos + N_SPACES) % N_SPACES;
  if (k == 0) k = N_SPACES;  // a full lap
  move_by(g, p, k);
}

inline void do_resume(Game& g) {
  if (g.phase == PH_OVER) return;
  if (!g.P[g.cur].alive) {
    next_turn(g);
    return;
  }
  if (g.resume == R_JAIL_MOVE) {
    g.resume = R_MANAGE;
    move_by(g, g.cur, g.pending_move);
    land(g, g.cur);
    return;
  }
  enter_post_move(g);
}

// Pay what can be paid; stop at the first debt that needs a decision.
inline void settle(Game& g) {
  while (g.n_debts > 0) {
    Debt d = g.debts[0];
    auto pop = [&]() {
      for (int i = 1; i < g.n_debts; i++) g.debts[i - 1] = g.debts[i];
      g.n_debts--;
    };
    if (!g.P[d.debtor].alive) {
      pop();
      continue;
    }
    if (g.P[d.debtor].cash >= d.amount) {
      g.P[d.debtor].cash -= d.amount;
      if (d.creditor >= 0 && g.P[d.creditor].alive) g.P[d.creditor].cash += d.amount;
      pop();
      continue;
    }
    if (liquidation(g, d.debtor) >= d.amount) {
      g.phase = PH_RAISE;
      return;
    }
    bankrupt(g, d.debtor, d.creditor);  // also pops debts[0]
    if (g.n_debts > 0 && g.debts[0].debtor == d.debtor) pop();
    if (count_alive(g) <= 1) {
      for (int p = 0; p < g.np; p++)
        if (g.P[p].alive) finish_game(g, p, false);
      return;
    }
  }
  do_resume(g);
}

inline void finish_landing(Game& g) {
  g.rent_mode = RM_NORMAL;
  g.resume = R_MANAGE;
  settle(g);
}

inline void start_auction(Game& g, int pos) {
  g.auc_prop = (int8_t)pos;
  g.auc_n = 0;
  for (int k = 0; k < g.np; k++) {
    int q = (g.cur + k) % g.np;
    if (g.P[q].alive) g.auc_order[g.auc_n++] = (int8_t)q;
  }
  g.auc_i = 0;
  for (int k = 0; k < MAXP; k++) g.auc_bid[k] = 0;
  g.phase = PH_AUCTION;
  g.stat_auctions++;
}

inline void resolve_auction(Game& g) {
  int best = -1, bamt = 0, second = 0;
  for (int k = 0; k < g.auc_n; k++) {
    int a = g.auc_bid[k];
    if (a > bamt) {
      second = bamt;
      bamt = a;
      best = g.auc_order[k];
    } else if (a > second) {
      second = a;
    }
  }
  if (best >= 0) {
    int pay = std::max(second, bid_amount(g.auc_prop, 1));
    pay = std::min(pay, bamt);
    g.P[best].cash -= pay;
    g.owner[g.auc_prop] = (int8_t)best;
  }
  finish_landing(g);
}

inline void land(Game& g, int p) {
  int pos = g.P[p].pos;
  int kind = SPACE_KIND[pos];
  if (kind <= 2) {
    int o = g.owner[pos];
    if (o < 0) {
      g.rent_mode = RM_NORMAL;
      if (g.P[p].cash >= SPACE_PRICE[pos]) g.phase = PH_BUY;
      else start_auction(g, pos);
      return;
    }
    if (o != p && !g.mortgaged[pos]) add_debt(g, p, o, rent_at(g, pos, g.last_roll, g.rent_mode));
    finish_landing(g);
    return;
  }
  switch (kind) {
    case 7:  // tax
      add_debt(g, p, -1, SPACE_TAX[pos]);
      finish_landing(g);
      return;
    case 8:
    case 9: {  // cards
      int d = kind == 8 ? 0 : 1;
      if (g.deck_left[d] == 0) {
        g.deck_left[d] = 0xFFFF;
        if (g.pass_holder[d] >= 0) g.deck_left[d] &= (uint16_t)~(1u << card_index_of_kind(d, C_RELEASE));
      }
      g.card_deck = (int8_t)d;
      g.phase = PH_CARD;
      return;
    }
    case 6:  // arrest
      send_to_jail(g, p);
      next_turn(g);
      return;
    default:
      finish_landing(g);
  }
}

inline int nearest(int pos, int grp) {
  for (int k = 1; k <= N_SPACES; k++) {
    int q = (pos + k) % N_SPACES;
    if (SPACE_GROUP[q] == grp) return q;
  }
  return pos;
}

inline void apply_card(Game& g, int d, int idx) {
  g.deck_left[d] &= (uint16_t)~(1u << idx);
  const int16_t* c = (d == 0 ? CARD_FORTUNE : CARD_CIVIC) + idx * 3;
  int kind = c[0], a = c[1], b = c[2], p = g.cur;
  Player& P = g.P[p];
  switch (kind) {
    case C_MOVE_TO:
      move_to(g, p, a);
      land(g, p);
      return;
    case C_MOVE_BY:
      move_by(g, p, a);
      land(g, p);
      return;
    case C_NEAREST_LINE:
      move_to(g, p, nearest(P.pos, G_LINE));
      g.rent_mode = RM_LINE_DOUBLE;
      land(g, p);
      return;
    case C_NEAREST_UTIL:
      move_to(g, p, nearest(P.pos, G_UTIL));
      g.rent_mode = RM_UTIL_TEN;
      land(g, p);
      return;
    case C_JAIL:
      send_to_jail(g, p);
      next_turn(g);
      return;
    case C_RELEASE:
      P.passes++;
      g.pass_holder[d] = (int8_t)p;
      break;
    case C_CASH:
      if (a > 0) P.cash += a;
      else add_debt(g, p, -1, -a);
      break;
    case C_EACH:
      for (int k = 1; k < g.np; k++) {
        int q = (p + k) % g.np;
        if (!g.P[q].alive) continue;
        if (a < 0) add_debt(g, p, q, -a);
        else add_debt(g, q, p, a);
      }
      break;
    case C_REPAIRS: {
      int cost = 0;
      for (int i = 0; i < N_STREETS; i++) {
        int pos = STREET_POS[i];
        if (g.owner[pos] != p) continue;
        cost += g.houses[pos] == 5 ? b : g.houses[pos] * a;
      }
      add_debt(g, p, -1, cost);
      break;
    }
    case C_CASH_PCT:
      P.cash -= P.cash * (-a) / 100;
      break;
  }
  finish_landing(g);
}

inline void apply_roll(Game& g, int sum, bool dbl) {
  g.last_roll = (int8_t)sum;
  int p = g.cur;
  if (dbl) {
    g.doubles++;
    if (g.doubles >= 3) {
      send_to_jail(g, p);
      next_turn(g);
      return;
    }
    g.reroll = 1;
  } else {
    g.reroll = 0;
  }
  move_by(g, p, sum);
  land(g, p);
}

inline void apply_jail_roll(Game& g, int sum, bool dbl) {
  g.last_roll = (int8_t)sum;
  Player& P = g.P[g.cur];
  g.reroll = 0;
  if (dbl) {
    P.in_jail = 0;
    P.jail_turns = 0;
    move_by(g, g.cur, sum);
    land(g, g.cur);
    return;
  }
  P.jail_turns++;
  if (P.jail_turns >= 3) {
    P.in_jail = 0;
    P.jail_turns = 0;
    g.pending_move = (int8_t)sum;
    add_debt(g, g.cur, -1, JAIL_FINE);
    g.resume = R_JAIL_MOVE;
    settle(g);
    return;
  }
  finish_landing(g);  // stays in the Lockup, but may still trade and build
}

// ------------------------------------------------------------------------------------------ decisions

inline int decider(const Game& g) {
  switch (g.phase) {
    case PH_AUCTION: return g.auc_order[g.auc_i];
    case PH_RAISE: return g.debts[0].debtor;
    case PH_RESPOND: return g.offer.partner;
    case PH_OVER: return -1;
    default: return g.cur;
  }
}

inline bool is_chance(const Game& g) {
  return g.phase == PH_ROLL || g.phase == PH_JAIL_ROLL || g.phase == PH_CARD;
}

inline bool can_build(const Game& g, int p, int pos) {
  if (g.owner[pos] != p || SPACE_KIND[pos] != 0) return false;
  int grp = SPACE_GROUP[pos];
  if ((g.sold_turn >> grp) & 1) return false;
  if (!owns_group(g, grp, p) || group_has_mortgage(g, grp)) return false;
  int h = g.houses[pos];
  if (h >= 5 || h != group_min_houses(g, grp)) return false;
  if (g.P[p].cash < SPACE_HOUSE_COST[pos]) return false;
  return h < 4 ? g.bank_houses > 0 : g.bank_hotels > 0;
}

inline bool can_sell(const Game& g, int p, int pos, bool raising) {
  if (g.owner[pos] != p || g.houses[pos] == 0) return false;
  int grp = SPACE_GROUP[pos];
  if (!raising && ((g.built_turn >> grp) & 1)) return false;
  return g.houses[pos] == group_max_houses(g, grp);
}

inline bool can_mortgage(const Game& g, int p, int pos) {
  if (g.owner[pos] != p || g.mortgaged[pos]) return false;
  int grp = SPACE_GROUP[pos];
  if (grp < N_DISTRICTS && group_buildings(g, grp) > 0) return false;
  return true;
}

inline bool can_unmortgage(const Game& g, int p, int pos) {
  if (g.owner[pos] != p || !g.mortgaged[pos]) return false;
  if ((g.mort_turn >> PROP_INDEX[pos]) & 1) return false;
  return g.P[p].cash >= unmort_cost(pos);
}

// Legal policy actions for the decider. Returns the count. Trade phases have no policy actions.
inline int legal_mask(const Game& g, uint8_t* m) {
  std::memset(m, 0, NUM_ACTIONS);
  int n = 0, p = decider(g);
  auto set = [&](int a) {
    m[a] = 1;
    n++;
  };
  switch (g.phase) {
    case PH_JAIL:
      set(A_ROLL_JAIL);
      if (g.P[p].cash >= JAIL_FINE) set(A_PAY_JAIL);
      if (g.P[p].passes > 0) set(A_PASS_JAIL);
      break;
    case PH_BUY:
      set(A_DECLINE);
      if (g.P[p].cash >= SPACE_PRICE[g.P[p].pos]) set(A_BUY);
      break;
    case PH_AUCTION:
      set(A_BID);
      for (int k = 1; k < N_BID; k++) {
        if (bid_amount(g.auc_prop, k) > g.P[p].cash) break;
        set(A_BID + k);
      }
      break;
    case PH_RAISE:
      for (int i = 0; i < N_STREETS; i++)
        if (can_sell(g, p, STREET_POS[i], true)) set(A_SELL + i);
      for (int i = 0; i < N_PROPS; i++)
        if (can_mortgage(g, p, PROP_POS[i])) set(A_MORT + i);
      break;
    case PH_MANAGE:
      set(A_END);
      if (g.manage_steps >= MANAGE_CAP) break;
      for (int i = 0; i < N_STREETS; i++) {
        if (can_build(g, p, STREET_POS[i])) set(A_BUILD + i);
        if (can_sell(g, p, STREET_POS[i], false)) set(A_SELL + i);
      }
      for (int i = 0; i < N_PROPS; i++) {
        if (can_mortgage(g, p, PROP_POS[i])) set(A_MORT + i);
        if (can_unmortgage(g, p, PROP_POS[i])) set(A_UNMORT + i);
      }
      break;
    default:
      break;
  }
  return n;
}

inline void build(Game& g, int p, int pos) {
  int h = g.houses[pos];
  g.P[p].cash -= SPACE_HOUSE_COST[pos];
  if (h < 4) g.bank_houses--;
  else {
    g.bank_hotels--;
    g.bank_houses += 4;
  }
  g.houses[pos]++;
  g.built_turn |= 1u << SPACE_GROUP[pos];
}

inline void sell(Game& g, int p, int pos) {
  int h = g.houses[pos], cost = SPACE_HOUSE_COST[pos];
  if (h == 5) {  // a hotel breaks into as many houses as the bank can supply, at most four
    int keep = std::min<int>(4, g.bank_houses);
    g.bank_hotels++;
    g.bank_houses -= keep;
    g.houses[pos] = (int8_t)keep;
    g.P[p].cash += (5 - keep) * cost / 2;
  } else {
    g.houses[pos]--;
    g.bank_houses++;
    g.P[p].cash += cost / 2;
  }
  g.sold_turn |= 1u << SPACE_GROUP[pos];
}

inline void end_manage(Game& g) {
  if (g.reroll && !g.P[g.cur].in_jail) {
    g.reroll = 0;
    g.phase = PH_ROLL;
    return;
  }
  next_turn(g);
}

inline void apply_action(Game& g, int a) {
  int p = decider(g);
  Player& P = g.P[p];
  switch (g.phase) {
    case PH_JAIL:
      if (a == A_PAY_JAIL) {
        P.cash -= JAIL_FINE;
        P.in_jail = 0;
        P.jail_turns = 0;
        g.phase = PH_ROLL;
      } else if (a == A_PASS_JAIL) {
        return_pass(g, p);
        P.in_jail = 0;
        P.jail_turns = 0;
        g.phase = PH_ROLL;
      } else {
        g.phase = PH_JAIL_ROLL;
      }
      return;
    case PH_BUY:
      if (a == A_BUY) {
        int pos = P.pos;
        P.cash -= SPACE_PRICE[pos];
        g.owner[pos] = (int8_t)p;
        finish_landing(g);
      } else {
        start_auction(g, P.pos);
      }
      return;
    case PH_AUCTION:
      g.auc_bid[g.auc_i] = (int16_t)bid_amount(g.auc_prop, a - A_BID);
      g.auc_i++;
      if (g.auc_i >= g.auc_n) resolve_auction(g);
      return;
    case PH_RAISE:
    case PH_MANAGE:
      if (a == A_END) {
        end_manage(g);
        return;
      }
      if (a >= A_BUILD && a < A_SELL) build(g, p, STREET_POS[a - A_BUILD]);
      else if (a >= A_SELL && a < A_MORT) sell(g, p, STREET_POS[a - A_SELL]);
      else if (a >= A_MORT && a < A_UNMORT) {
        int pos = PROP_POS[a - A_MORT];
        g.mortgaged[pos] = 1;
        P.cash += mort_value(pos);
        g.mort_turn |= 1u << (a - A_MORT);
      } else {
        int pos = PROP_POS[a - A_UNMORT];
        g.mortgaged[pos] = 0;
        P.cash -= unmort_cost(pos);
      }
      if (g.phase == PH_RAISE) settle(g);
      else g.manage_steps++;
      return;
    default:
      return;
  }
}

// ------------------------------------------------------------------------------------------ trades

inline bool trade_feasible(const Game& g, const Trade& t) {
  const Player& A = g.P[t.proposer];
  const Player& B = g.P[t.partner];
  if (!A.alive || !B.alive || t.proposer == t.partner) return false;
  int ia = 0, ib = 0;  // transfer interest each side owes on mortgaged deeds received
  for (int i = 0; i < N_PROPS; i++) {
    int pos = PROP_POS[i];
    if ((t.give >> i) & 1) {
      if (g.owner[pos] != t.proposer || g.houses[pos]) return false;
      int grp = SPACE_GROUP[pos];
      if (grp < N_DISTRICTS && group_buildings(g, grp)) return false;
      if (g.mortgaged[pos]) ib += interest(pos);
    }
    if ((t.get >> i) & 1) {
      if (g.owner[pos] != t.partner || g.houses[pos]) return false;
      int grp = SPACE_GROUP[pos];
      if (grp < N_DISTRICTS && group_buildings(g, grp)) return false;
      if (g.mortgaged[pos]) ia += interest(pos);
    }
  }
  if (t.cash > 0 && A.cash < t.cash + ia) return false;
  if (t.cash < 0 && B.cash < -t.cash + ib) return false;
  if (A.cash - std::max(0, (int)t.cash) < ia) return false;
  if (B.cash - std::max(0, -(int)t.cash) < ib) return false;
  return true;
}

inline void apply_trade(Game& g, const Trade& t) {
  Player& A = g.P[t.proposer];
  Player& B = g.P[t.partner];
  A.cash -= t.cash;
  B.cash += t.cash;
  for (int i = 0; i < N_PROPS; i++) {
    int pos = PROP_POS[i];
    if ((t.give >> i) & 1) {
      g.owner[pos] = t.partner;
      if (g.mortgaged[pos]) B.cash -= interest(pos);
    }
    if ((t.get >> i) & 1) {
      g.owner[pos] = t.proposer;
      if (g.mortgaged[pos]) A.cash -= interest(pos);
    }
  }
  g.stat_trades++;
}

inline void remember_rejection(Game& g, const Trade& t) {
  int k = g.n_rejected < 8 ? g.n_rejected++ : (int)(g.turn % 8);
  g.rejected[k] = {t.proposer, t.partner, t.give, t.get, g.turn};
}

inline bool recently_rejected(const Game& g, const Trade& t) {
  int alive = count_alive(g);
  for (int k = 0; k < g.n_rejected; k++) {
    const Rejected& r = g.rejected[k];
    if (r.proposer == t.proposer && r.partner == t.partner && r.give == t.give && r.get == t.get &&
        g.turn - r.turn < 3 * alive)
      return true;
  }
  return false;
}

// Proposal chosen (index into candidates) or declined (t == nullptr).
inline void apply_proposal(Game& g, const Trade* t) {
  if (t == nullptr) {
    g.traded = 1;
    g.phase = PH_MANAGE;
    return;
  }
  g.offer = *t;
  g.phase = PH_RESPOND;
}

inline void apply_response(Game& g, bool accept) {
  if (accept && trade_feasible(g, g.offer)) apply_trade(g, g.offer);
  else remember_rejection(g, g.offer);
  g.traded = 1;
  g.phase = PH_MANAGE;
}

// ------------------------------------------------------------------------------------------ chance

// Chance outcomes of the current state: codes and probabilities. Returns the count.
inline int chance_outcomes(const Game& g, int* code, double* prob) {
  if (g.phase == PH_ROLL || g.phase == PH_JAIL_ROLL) {
    for (int k = 0; k < N_ROLL_OUTCOMES; k++) {
      code[k] = k;
      prob[k] = ROLL_W36[k] / 36.0;
    }
    return N_ROLL_OUTCOMES;
  }
  if (g.phase == PH_CARD) {
    int n = 0, left = __builtin_popcount(g.deck_left[g.card_deck]);
    for (int i = 0; i < N_CARDS; i++)
      if ((g.deck_left[g.card_deck] >> i) & 1) {
        code[n] = i;
        prob[n++] = 1.0 / left;
      }
    return n;
  }
  return 0;
}

inline void apply_outcome(Game& g, int code) {
  if (g.phase == PH_ROLL) apply_roll(g, ROLL_SUM[code], ROLL_DBL[code]);
  else if (g.phase == PH_JAIL_ROLL) apply_jail_roll(g, ROLL_SUM[code], ROLL_DBL[code]);
  else if (g.phase == PH_CARD) apply_card(g, g.card_deck, code);
}

inline int sample_outcome(const Game& g, uint64_t& rng) {
  if (g.phase == PH_CARD) {
    uint16_t m = g.deck_left[g.card_deck];
    int k = rand_int(rng, __builtin_popcount(m));
    for (int i = 0; i < N_CARDS; i++)
      if ((m >> i) & 1) {
        if (k == 0) return i;
        k--;
      }
    return 0;
  }
  int d1 = 1 + rand_int(rng, 6), d2 = 1 + rand_int(rng, 6);
  int s = d1 + d2;
  bool dbl = d1 == d2;
  for (int k = 0; k < N_ROLL_OUTCOMES; k++)
    if (ROLL_SUM[k] == s && ROLL_DBL[k] == dbl) return k;
  return 0;
}
