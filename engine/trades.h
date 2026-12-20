// Trade candidates.
//
// A trade is any exchange of deeds and cash between two players, which is far too many options to score
// one by one. Almost every trade worth making is about districts: it completes one for somebody, or
// moves a deed toward that. So the generator builds deals from district structure, then prices each
// at a grid of cash amounts. Who proposes what, at which price, is decided elsewhere: by the network's
// win forecasts for learned players (freehold/agent.py) and by a heuristic for scripted bots (bots.h).
#pragma once
#include <vector>

#include "game.h"

constexpr int MAX_CANDS = 48;

struct GroupView {
  uint32_t mask_of[MAXP];  // deeds of this group held by each player
  int cnt[MAXP];
};

inline void group_view(const Game& g, int grp, GroupView& v) {
  for (int q = 0; q < MAXP; q++) v.mask_of[q] = 0, v.cnt[q] = 0;
  const int8_t* m = group_members(grp);
  for (int k = 0; k < GROUP_SIZE[grp]; k++) {
    int o = g.owner[m[k]];
    if (o >= 0) {
      v.mask_of[o] |= 1u << PROP_INDEX[m[k]];
      v.cnt[o]++;
    }
  }
}

inline int mask_price(uint32_t mask) {
  int v = 0;
  for (int i = 0; i < N_PROPS; i++)
    if ((mask >> i) & 1) v += SPACE_PRICE[PROP_POS[i]];
  return v;
}

inline int round10(double x) { return (int)(10 * std::lround(x / 10.0)); }

// Deeds that `a` can take from `b` to own the whole group (all of the group's other deeds are b's).
inline uint32_t completion_from(const Game& g, int grp, int a, int b, const GroupView& v) {
  if (v.cnt[a] == 0 || v.cnt[b] == 0) return 0;
  if (v.cnt[a] + v.cnt[b] != GROUP_SIZE[grp]) return 0;
  if (grp < N_DISTRICTS && group_buildings(g, grp)) return 0;
  return v.mask_of[b];
}

inline void push_priced(const Game& g, std::vector<Trade>& out, int a, int b, uint32_t give, uint32_t get,
                        double scale, const float* grid, int n_grid) {
  int last = INT32_MIN;
  for (int k = 0; k < n_grid && (int)out.size() < MAX_CANDS; k++) {
    Trade t{(int8_t)a, (int8_t)b, give, get, round10(grid[k] * scale)};
    if (t.cash == last) continue;
    last = t.cash;
    if (!trade_feasible(g, t)) continue;
    if (recently_rejected(g, t)) return;  // the partner said no to this deal recently, at some price
    out.push_back(t);
  }
}

inline uint64_t trade_signature(const std::vector<Trade>& c) {
  uint64_t h = 1469598103934665603ull, prev = 0;
  for (const Trade& t : c) {  // deal structures only; how many prices are affordable does not count
    uint64_t x = ((uint64_t)t.give << 32) ^ t.get ^ ((uint64_t)t.partner << 60);
    if (x == prev) continue;
    prev = x;
    h = (h ^ x) * 1099511628211ull;
  }
  return h;
}

// Candidate trades the current player could propose.
inline void gen_trades(const Game& g, std::vector<Trade>& out) {
  out.clear();
  int a = g.cur;
  static const float SWAP[] = {-0.4f, -0.15f, 0.f, 0.15f, 0.4f};
  static const float BUY[] = {0.8f, 1.1f, 1.5f, 2.f, 2.8f};
  static const float SELL[] = {-0.8f, -1.1f, -1.5f, -2.f, -2.8f};
  static const float ADV_BUY[] = {0.9f, 1.4f};
  static const float ADV_SELL[] = {-0.9f, -1.4f};
  GroupView views[N_DISTRICTS + 2];
  for (int grp = 0; grp < N_DISTRICTS + 2; grp++) group_view(g, grp, views[grp]);
  for (int pass = 0; pass < 3; pass++) {
    for (int k = 1; k < g.np; k++) {
      int b = (a + k) % g.np;
      if (!g.P[b].alive) continue;
      uint32_t need_a[N_DISTRICTS + 2], need_b[N_DISTRICTS + 2];
      for (int grp = 0; grp < N_DISTRICTS + 2; grp++) {
        need_a[grp] = completion_from(g, grp, a, b, views[grp]);
        need_b[grp] = completion_from(g, grp, b, a, views[grp]);
      }
      if (pass == 0) {  // both sides complete a group
        for (int ga = 0; ga < N_DISTRICTS; ga++) {
          if (!need_a[ga]) continue;
          for (int gb = 0; gb < N_DISTRICTS; gb++) {
            if (!need_b[gb] || gb == ga) continue;
            double scale = std::max(mask_price(need_a[ga]), mask_price(need_b[gb]));
            push_priced(g, out, a, b, need_b[gb], need_a[ga], scale, SWAP, 5);
          }
        }
      } else if (pass == 1) {  // one side completes a group, for cash
        for (int grp = 0; grp < N_DISTRICTS + 2; grp++) {
          if (need_a[grp]) push_priced(g, out, a, b, 0, need_a[grp], mask_price(need_a[grp]), BUY, 5);
          if (need_b[grp]) push_priced(g, out, a, b, need_b[grp], 0, mask_price(need_b[grp]), SELL, 5);
        }
      } else {  // a single deed that leaves the receiver one deed short of a district
        for (int grp = 0; grp < N_DISTRICTS; grp++) {
          const GroupView& v = views[grp];
          if (need_a[grp] || need_b[grp] || group_buildings(g, grp)) continue;
          int size = GROUP_SIZE[grp];
          if (v.cnt[a] == size - 2 && v.cnt[a] > 0 && v.cnt[b] > 0)
            for (int i = 0; i < N_PROPS; i++)
              if ((v.mask_of[b] >> i) & 1)
                push_priced(g, out, a, b, 0, 1u << i, SPACE_PRICE[PROP_POS[i]], ADV_BUY, 2);
          if (v.cnt[b] == size - 2 && v.cnt[b] > 0 && v.cnt[a] > 0)
            for (int i = 0; i < N_PROPS; i++)
              if ((v.mask_of[a] >> i) & 1)
                push_priced(g, out, a, b, 1u << i, 0, SPACE_PRICE[PROP_POS[i]], ADV_SELL, 2);
        }
      }
    }
  }
}
