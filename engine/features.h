// Observation features, from the point of view of one player ("me").
//
// Players are listed by seat relative to me: 0 is me, 1 plays next, and so on. A table of two or three
// players leaves the last slots empty. Static facts about each space (kind, district, price, rents) are
// not written here: the network holds them in a fixed table. What is written is everything that changes.
#pragma once
#include "game.h"

constexpr int F_SPACE = 38, F_PLAYER = 35, F_GLOBAL = 36;
constexpr int OBS_DIM = N_SPACES * F_SPACE + MAXP * F_PLAYER + F_GLOBAL;
static const char* FEATURE_LAYOUT =
    "space=owner:5,mortgaged:1,houses:6,rent:2,group_share:4,group_full:1,group_mort:1,land:4,income:1,"
    "dist:4,focus:2,legal:4,completes_mine:1,completes_other:1,houses_scalar:1;"
    "player=present:1,alive:1,seat:4,cash:2,worth:2,pos:3,jail:3,deeds:3,districts:1,buildings:2,"
    "income:1,exposure:1,risk:2,turn:2,debt:1,rank:1,reroll:1,style:4;"
    "global=table:3,alive:1,decision:8,round:2,bank:2,doubles:3,last_roll:1,focus:2,auction:2,debt:2,"
    "manage:2,decks:4,reroll:1,rounds_left:1,cash_total:1,me_jail:1";

inline int decision_slot(int phase) {
  switch (phase) {
    case PH_JAIL: return 0;
    case PH_BUY: return 1;
    case PH_AUCTION: return 2;
    case PH_RAISE: return 3;
    case PH_MANAGE: return 4;
    case PH_TRADE: return 5;
    case PH_RESPOND: return 6;
    default: return 7;
  }
}

struct Derived {
  int rent[N_SPACES];
  int seat_of_rel[MAXP];  // absolute seat for each relative slot, -1 if empty
  int rel_of_seat[MAXP];
  float land[MAXP][N_SPACES];  // by absolute seat
  int cnt[N_DISTRICTS + 2][MAXP];
  float income[MAXP], exposure[MAXP], risk_bust[MAXP], risk_raise[MAXP];
  int worth[MAXP], liq[MAXP];
};

inline void derive(const Game& g, int me, Derived& D) {
  for (int x = 0; x < N_SPACES; x++) D.rent[x] = is_prop(x) ? rent_now(g, x) : 0;
  for (int r = 0; r < MAXP; r++) D.seat_of_rel[r] = -1, D.rel_of_seat[r] = -1;
  for (int r = 0; r < g.np; r++) {
    int q = (me + r) % g.np;
    D.seat_of_rel[r] = q;
    D.rel_of_seat[q] = r;
  }
  std::memset(D.land, 0, sizeof(D.land));
  for (int q = 0; q < g.np; q++) {
    if (!g.P[q].alive) continue;
    const float* L = &LAND1[g.P[q].pos * N_SPACES];
    for (int x = 0; x < N_SPACES; x++) D.land[q][x] = L[x];
  }
  std::memset(D.cnt, 0, sizeof(D.cnt));
  for (int i = 0; i < N_PROPS; i++) {
    int pos = PROP_POS[i], o = g.owner[pos];
    if (o >= 0) D.cnt[SPACE_GROUP[pos]][o]++;
  }
  for (int q = 0; q < g.np; q++) {
    D.income[q] = D.exposure[q] = D.risk_bust[q] = D.risk_raise[q] = 0;
    D.worth[q] = g.P[q].alive ? net_worth(g, q) : 0;
    D.liq[q] = g.P[q].alive ? liquidation(g, q) : 0;
  }
  for (int x = 0; x < N_SPACES; x++) {
    int o = is_prop(x) ? g.owner[x] : -1;
    int pay = SPACE_TAX[x];
    for (int q = 0; q < g.np; q++) {
      if (!g.P[q].alive) continue;
      float pl = D.land[q][x];
      if (pl == 0) continue;
      int due = pay + ((o >= 0 && o != q) ? D.rent[x] : 0);
      if (o >= 0 && o != q) D.income[o] += pl * D.rent[x];
      D.exposure[q] += pl * due;
      if (due > D.liq[q]) D.risk_bust[q] += pl;
      if (due > g.P[q].cash) D.risk_raise[q] += pl;
    }
  }
}

inline void write_obs(const Game& g, int me, float* o) {
  Derived D;
  derive(g, me, D);
  std::memset(o, 0, sizeof(float) * OBS_DIM);
  int dec = decider(g);
  int focus = -1;
  if (g.phase == PH_BUY) focus = g.P[g.cur].pos;
  else if (g.phase == PH_AUCTION) focus = g.auc_prop;

  // ---- spaces
  for (int x = 0; x < N_SPACES; x++) {
    float* s = o + x * F_SPACE;
    int grp = SPACE_GROUP[x];
    bool prop = is_prop(x);
    int own = prop ? g.owner[x] : -1;
    if (prop) {
      s[own < 0 ? 0 : 1 + D.rel_of_seat[own]] = 1;
      s[5] = g.mortgaged[x];
      if (SPACE_KIND[x] == 0) s[6 + g.houses[x]] = 1;
      s[12] = D.rent[x] / 500.f;
      s[13] = std::log1p((float)D.rent[x]) / 7.f;
      for (int q = 0; q < g.np; q++) s[14 + D.rel_of_seat[q]] = (float)D.cnt[grp][q] / GROUP_SIZE[grp];
      s[18] = own >= 0 && D.cnt[grp][own] == GROUP_SIZE[grp];
      s[19] = group_has_mortgage(g, grp);
    }
    for (int q = 0; q < g.np; q++) {
      int r = D.rel_of_seat[q];
      s[20 + r] = D.land[q][x] * 10.f;
      if (g.P[q].alive) s[25 + r] = ((x - g.P[q].pos + N_SPACES) % N_SPACES) / 40.f;
    }
    if (own >= 0) {
      float inc = 0;
      for (int q = 0; q < g.np; q++)
        if (q != own) inc += D.land[q][x] * D.rent[x];
      s[24] = inc / 100.f;
    }
    s[29] = x == focus;
    s[30] = x == g.P[g.cur].pos;
    if (prop && dec == me) {
      if (SPACE_KIND[x] == 0) {
        s[31] = (g.phase == PH_MANAGE) && can_build(g, me, x);
        s[32] = (g.phase == PH_MANAGE || g.phase == PH_RAISE) && can_sell(g, me, x, g.phase == PH_RAISE);
      }
      s[33] = (g.phase == PH_MANAGE || g.phase == PH_RAISE) && can_mortgage(g, me, x);
      s[34] = g.phase == PH_MANAGE && can_unmortgage(g, me, x);
    }
    if (prop && own != me) {
      int mine = D.cnt[grp][me];
      s[35] = mine == GROUP_SIZE[grp] - 1;  // acquiring this deed completes the group for me
      for (int q = 0; q < g.np; q++)
        if (q != me && q != own && D.cnt[grp][q] == GROUP_SIZE[grp] - 1) s[36] = 1;
    }
    if (prop) s[37] = g.houses[x] / 5.f;
  }

  // ---- players
  float* pl = o + N_SPACES * F_SPACE;
  int worth_rank[MAXP];
  for (int q = 0; q < g.np; q++) {
    worth_rank[q] = 0;
    for (int k = 0; k < g.np; k++)
      if (k != q && g.P[k].alive && D.worth[k] > D.worth[q]) worth_rank[q]++;
  }
  for (int r = 0; r < g.np; r++) {
    int q = D.seat_of_rel[r];
    const Player& P = g.P[q];
    float* f = pl + r * F_PLAYER;
    f[0] = 1;
    f[1] = P.alive;
    f[2 + r] = 1;
    if (g.style[q] > 0 && g.style[q] <= 4) f[30 + g.style[q]] = 1;  // 31..34: a known scripted bot
    if (!P.alive) continue;
    f[6] = P.cash / 1500.f;
    f[7] = std::log1p((float)std::max(0, (int)P.cash)) / 8.f;
    f[8] = D.worth[q] / 4000.f;
    f[9] = D.liq[q] / 4000.f;
    f[10] = P.pos / 40.f;
    f[11] = std::sin(P.pos * 6.2831853f / 40.f);
    f[12] = std::cos(P.pos * 6.2831853f / 40.f);
    f[13] = P.in_jail;
    f[14] = P.jail_turns / 3.f;
    f[15] = P.passes;
    int deeds = 0, nd = 0, nh = 0, nhot = 0;
    for (int i = 0; i < N_PROPS; i++) {
      int pos = PROP_POS[i];
      if (g.owner[pos] != q) continue;
      deeds++;
      if (g.houses[pos] == 5) nhot++;
      else nh += g.houses[pos];
    }
    for (int grp = 0; grp < N_DISTRICTS; grp++) nd += D.cnt[grp][q] == GROUP_SIZE[grp];
    f[16] = deeds / 28.f;
    f[17] = D.cnt[G_LINE][q] / 4.f;
    f[18] = D.cnt[G_UTIL][q] / 2.f;
    f[19] = nd / 4.f;
    f[20] = nh / 32.f;
    f[21] = nhot / 12.f;
    f[22] = D.income[q] / 200.f;
    f[23] = D.exposure[q] / 200.f;
    f[24] = D.risk_bust[q];
    f[25] = D.risk_raise[q];
    f[26] = q == g.cur;
    f[27] = q == dec;
    int debt = 0;
    for (int k = 0; k < g.n_debts; k++)
      if (g.debts[k].debtor == q) debt += g.debts[k].amount;
    f[28] = debt / 1000.f;
    f[29] = worth_rank[q] / 3.f;
    f[30] = (q == g.cur) ? g.reroll : 0;
  }

  // ---- game
  float* G = pl + MAXP * F_PLAYER;
  G[g.np - 2] = 1;
  G[3] = count_alive(g) / 4.f;
  G[4 + decision_slot(g.phase)] = 1;
  G[12] = (float)g.round / std::max(1, (int)g.round_cap);
  G[13] = std::log1p((float)g.round) / 5.f;
  G[14] = g.bank_houses / 32.f;
  G[15] = g.bank_hotels / 12.f;
  G[16 + std::min<int>(g.doubles, 2)] = 1;
  G[19] = g.last_roll / 12.f;
  if (focus >= 0) {
    G[20] = SPACE_PRICE[focus] / 400.f;
    G[21] = (g.P[me].cash - SPACE_PRICE[focus]) / 1500.f;
  }
  if (g.phase == PH_AUCTION) {
    int lv = 0;
    for (int k = 1; k < N_BID; k++)
      if (bid_amount(g.auc_prop, k) <= g.P[me].cash) lv = k;
    G[22] = lv / (float)(N_BID - 1);
    G[23] = g.auc_i / (float)std::max(1, (int)g.auc_n);
  }
  if (g.n_debts > 0) {
    G[24] = g.debts[0].amount / 1000.f;
    if (g.debts[0].debtor == me) G[25] = (g.debts[0].amount - g.P[me].cash) / 1000.f;
  }
  G[26] = g.manage_steps / (float)MANAGE_CAP;
  G[27] = g.traded;
  G[28] = __builtin_popcount(g.deck_left[0]) / 16.f;
  G[29] = __builtin_popcount(g.deck_left[1]) / 16.f;
  G[30] = g.pass_holder[0] < 0;
  G[31] = g.pass_holder[1] < 0;
  G[32] = g.reroll;
  G[33] = (float)(g.round_cap - g.round) / std::max(1, (int)g.round_cap);
  int total = 0;
  for (int q = 0; q < g.np; q++) total += g.P[q].alive ? g.P[q].cash : 0;
  G[34] = total / 6000.f;
  G[35] = g.P[me].in_jail;
}
