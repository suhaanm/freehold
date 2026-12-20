// Freehold engine: C API over the rules (game.h), features, trades, bots and search.
//
// The vectorized environment holds many games. Each seat has a controller: an external controller id
// (>= 0, a network on the Python side) or a scripted bot (< 0). Chance events, forced moves and bot
// moves all run inside C++; a call returns only when every listed game waits on an external decision.
#include <atomic>
#include <cstddef>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "bots.h"
#include "features.h"
#include "game.h"
#include "trades.h"

#define API extern "C" __attribute__((visibility("default")))

// ------------------------------------------------------------------------------------------ thread pool

class Pool {
 public:
  explicit Pool(int n) {
    for (int i = 0; i < n - 1; i++) th_.emplace_back([this] { loop(); });
  }
  ~Pool() {
    {
      std::lock_guard<std::mutex> lk(m_);
      stop_ = true;
      gen_++;
    }
    cv_.notify_all();
    for (auto& t : th_) t.join();
  }
  int size() const { return (int)th_.size() + 1; }
  void run(int n_items, const std::function<void(int)>& f) {
    if (th_.empty() || n_items < 2) {
      for (int i = 0; i < n_items; i++) f(i);
      return;
    }
    {
      std::lock_guard<std::mutex> lk(m_);
      job_ = &f;
      total_ = n_items;
      next_ = 0;
      active_ = (int)th_.size();
      gen_++;
    }
    cv_.notify_all();
    work();
    std::unique_lock<std::mutex> lk(m_);
    done_.wait(lk, [&] { return active_ == 0; });
    job_ = nullptr;
  }

 private:
  void work() {
    for (;;) {
      int i = next_.fetch_add(1);
      if (i >= total_) break;
      (*job_)(i);
    }
  }
  void loop() {
    uint64_t seen = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] { return gen_ != seen; });
        seen = gen_;
        if (stop_) return;
      }
      work();
      {
        std::lock_guard<std::mutex> lk(m_);
        if (--active_ == 0) done_.notify_one();
      }
    }
  }
  std::vector<std::thread> th_;
  std::mutex m_;
  std::condition_variable cv_, done_;
  const std::function<void(int)>* job_ = nullptr;
  std::atomic<int> next_{0};
  int total_ = 0, active_ = 0;
  uint64_t gen_ = 0;
  bool stop_ = false;
};

// Run f(i) for every i in [0, n) on the pool, in chunks.
inline void parallel_for(Pool& pool, int n, const std::function<void(int)>& f) {
  int chunks = std::min(n, pool.size() * 4);
  if (chunks <= 1) {
    for (int i = 0; i < n; i++) f(i);
    return;
  }
  pool.run(chunks, [&](int c) {
    int lo = (int)((int64_t)n * c / chunks), hi = (int)((int64_t)n * (c + 1) / chunks);
    for (int i = lo; i < hi; i++) f(i);
  });
}

// ------------------------------------------------------------------------------------------ environment

enum DecisionKind { DK_OVER = 0, DK_POLICY = 1, DK_TRADE = 2, DK_RESPOND = 3 };

struct Env {
  Game g;
  int8_t ctrl[MAXP];
  uint64_t rng;
  std::vector<Trade> cands;
  int32_t errors;
  int32_t bot_accepted = 0;  // offers from external seats that a scripted bot accepted (learning partner models)
  // Optional log of chance events: the state before each one, then the outcome code (luck accounting).
  bool clog_on = false;
  std::vector<uint8_t> clog;
};

constexpr int CLOG_ENTRY = (int)sizeof(Game) + 4;

constexpr int MAX_INTERNAL_STEPS = 200000;

// Advance until an external controller must decide, or the game ends.
inline void advance(Env& e) {
  Game& g = e.g;
  for (int guard = 0; guard < MAX_INTERNAL_STEPS; guard++) {
    if (g.phase == PH_OVER) return;
    if (is_chance(g)) {
      int32_t o = sample_outcome(g, e.rng);
      if (e.clog_on) {
        size_t k = e.clog.size();
        e.clog.resize(k + CLOG_ENTRY);
        std::memcpy(&e.clog[k], &g, sizeof(Game));
        std::memcpy(&e.clog[k + sizeof(Game)], &o, 4);
      }
      apply_outcome(g, o);
      continue;
    }
    int d = decider(g), c = e.ctrl[d];
    if (g.phase == PH_TRADE) {
      gen_trades(g, e.cands);
      if (e.cands.empty()) {
        apply_proposal(g, nullptr);
        continue;
      }
      // The same deals were on the table recently and nobody proposed: skip until the next round.
      uint64_t sig = trade_signature(e.cands);
      if (g.trade_sig[g.cur] == sig && g.turn - g.trade_sig_turn[g.cur] < 2 * count_alive(g)) {
        apply_proposal(g, nullptr);
        continue;
      }
      g.trade_sig[g.cur] = sig;
      g.trade_sig_turn[g.cur] = g.turn;
      if (c < 0) {
        int k = bot_propose(g, -1 - c, e.cands);
        apply_proposal(g, k >= 0 ? &e.cands[k] : nullptr);
        continue;
      }
      return;
    }
    if (g.phase == PH_RESPOND) {
      if (c < 0) {
        bool acc = bot_accepts(g, -1 - c);
        if (acc && e.ctrl[g.offer.proposer] >= 0 && trade_feasible(g, g.offer)) e.bot_accepted++;
        apply_response(g, acc);
        continue;
      }
      return;
    }
    uint8_t m[NUM_ACTIONS];
    int n = legal_mask(g, m);
    if (n == 1) {
      for (int a = 0; a < NUM_ACTIONS; a++)
        if (m[a]) {
          apply_action(g, a);
          break;
        }
      continue;
    }
    if (n == 0) {  // never expected; end the game rather than spin
      e.errors++;
      end_by_cap(g);
      return;
    }
    if (c < 0) {
      apply_action(g, bot_action(g, -1 - c, e.rng));
      continue;
    }
    return;
  }
  e.errors++;
  end_by_cap(g);
}

inline int decision_kind(const Game& g) {
  if (g.phase == PH_OVER) return DK_OVER;
  if (g.phase == PH_TRADE) return DK_TRADE;
  if (g.phase == PH_RESPOND) return DK_RESPOND;
  return DK_POLICY;
}

// Apply an external choice: an action (policy), a candidate index or -1 (trade), 1/0 (respond).
inline void apply_external(Env& e, int act) {
  Game& g = e.g;
  if (g.phase == PH_TRADE) {
    apply_proposal(g, (act >= 0 && act < (int)e.cands.size()) ? &e.cands[act] : nullptr);
  } else if (g.phase == PH_RESPOND) {
    apply_response(g, act != 0);
  } else if (g.phase != PH_OVER) {
    uint8_t m[NUM_ACTIONS];
    legal_mask(g, m);
    if (act < 0 || act >= NUM_ACTIONS || !m[act]) {
      e.errors++;
      for (act = 0; act < NUM_ACTIONS && !m[act]; act++) {
      }
    }
    apply_action(g, act);
  }
}

// The two states a trade decision compares: the window closed with no trade, or with trade t.
inline void state_without_trade(const Game& g, Game& out) {
  out = g;
  out.traded = 1;
  out.phase = PH_MANAGE;
}

inline void state_with_trade(const Game& g, const Trade& t, Game& out) {
  out = g;
  apply_trade(out, t);
  out.traded = 1;
  out.phase = PH_MANAGE;
}

constexpr int INFO_DIM = 15;
constexpr int DESC_DIM = 7;
constexpr int SNAP_DIM = 32 + MAXP * 8 + N_SPACES * 3;

struct LuckLeaf {
  Game g;
  double p;
  int32_t top;
};

struct VecEnv {
  std::vector<Env> envs;
  Pool pool;
  std::vector<std::vector<LuckLeaf>> luck;  // leaves of the last luck expansion, per event
  std::vector<std::vector<int32_t>> luck_codes;
  bool show_styles = true;  // tell the players which seats are scripted bots
  VecEnv(int n, int threads) : envs(n), pool(threads) {}
};

inline int8_t seat_style(const VecEnv& v, int8_t ctrl) { return (v.show_styles && ctrl < 0) ? (int8_t)(-ctrl) : 0; }

// ------------------------------------------------------------------------------------------ dims


API int fh_obs_dim() { return OBS_DIM; }
API int fh_num_actions() { return NUM_ACTIONS; }
API int fh_info_dim() { return INFO_DIM; }
API int fh_desc_dim() { return DESC_DIM; }
API int fh_snap_dim() { return SNAP_DIM; }
API int fh_max_cands() { return MAX_CANDS; }
API int fh_game_bytes() { return (int)sizeof(Game); }
API int fh_phase_offset() { return (int)offsetof(Game, phase); }
API const char* fh_feature_layout() { return FEATURE_LAYOUT; }
API void fh_dims(int32_t* out) {
  out[0] = N_SPACES;
  out[1] = F_SPACE;
  out[2] = MAXP;
  out[3] = F_PLAYER;
  out[4] = F_GLOBAL;
  out[5] = N_BID;
  out[6] = A_BID;
  out[7] = A_BUILD;
  out[8] = A_SELL;
  out[9] = A_MORT;
  out[10] = A_UNMORT;
  out[11] = N_PROPS;
  out[12] = N_STREETS;
  out[13] = NUM_PHASES;
}
API void fh_tables(int32_t* kind, int32_t* group, int32_t* price, int32_t* house_cost, int32_t* rents,
                   int32_t* tax, float* stat_land) {
  for (int x = 0; x < N_SPACES; x++) {
    kind[x] = SPACE_KIND[x];
    group[x] = SPACE_GROUP[x];
    price[x] = SPACE_PRICE[x];
    house_cost[x] = SPACE_HOUSE_COST[x];
    tax[x] = SPACE_TAX[x];
    stat_land[x] = STAT_LAND[x];
    for (int k = 0; k < 6; k++) rents[x * 6 + k] = STREET_RENT[x * 6 + k];
  }
}
API int fh_bid_amount(int pos, int level) { return bid_amount(pos, level); }

// ------------------------------------------------------------------------------------------ vec env API

API void* venv_create(int n, int threads) { return new VecEnv(n, std::max(1, threads)); }
API void venv_free(void* p) { delete (VecEnv*)p; }
API int venv_size(void* p) { return (int)((VecEnv*)p)->envs.size(); }

// Start new games in the listed envs. ctrl is n x 4 controller codes; seeds one per env.
API void venv_reset(void* p, int n, const int32_t* idx, const int32_t* np, const int32_t* ctrl,
                    const uint64_t* seeds, int round_cap, int trades_on) {
  VecEnv& v = *(VecEnv*)p;
  parallel_for(v.pool, n, [&](int k) {
    Env& e = v.envs[idx[k]];
    reset_game(e.g, np[k], round_cap, trades_on != 0);
    for (int s = 0; s < MAXP; s++) {
      e.ctrl[s] = (int8_t)ctrl[k * MAXP + s];
      e.g.style[s] = seat_style(v, e.ctrl[s]);  // bot k has ctrl -1-k: style k+1
    }
    e.rng = seeds[k];
    e.g.cur = (int8_t)(next_u64(e.rng) % (uint64_t)np[k]);  // random first player
    e.errors = 0;
    e.bot_accepted = 0;
    e.clog.clear();
    advance(e);
  });
}

API void venv_step(void* p, int n, const int32_t* idx, const int32_t* act) {
  VecEnv& v = *(VecEnv*)p;
  parallel_for(v.pool, n, [&](int k) {
    Env& e = v.envs[idx[k]];
    apply_external(e, act[k]);
    advance(e);
  });
}

API void venv_info(void* p, int32_t* out) {
  VecEnv& v = *(VecEnv*)p;
  for (size_t i = 0; i < v.envs.size(); i++) {
    const Env& e = v.envs[i];
    const Game& g = e.g;
    int32_t* o = out + i * INFO_DIM;
    int d = decider(g);
    o[0] = decision_kind(g);
    o[1] = g.phase;
    o[2] = d;
    o[3] = d >= 0 ? e.ctrl[d] : -99;
    o[4] = g.winner;
    o[5] = g.np;
    o[6] = g.round;
    o[7] = g.turn;
    o[8] = g.by_cap;
    o[9] = g.phase == PH_TRADE ? (int)e.cands.size() : 0;
    o[10] = count_alive(g);
    o[11] = g.stat_trades;
    o[12] = e.errors;
    o[13] = g.stat_auctions;
    o[14] = e.bot_accepted;
  }
}

API void venv_obs(void* p, int n, const int32_t* idx, float* obs, uint8_t* mask) {
  VecEnv& v = *(VecEnv*)p;
  parallel_for(v.pool, n, [&](int k) {
    const Game& g = v.envs[idx[k]].g;
    write_obs(g, decider(g), obs + (size_t)k * OBS_DIM);
    if (mask) legal_mask(g, mask + (size_t)k * NUM_ACTIONS);
  });
}

// Observations of each env's seat `seats[k]` (used for value estimates of every player).
API void venv_obs_seat(void* p, int n, const int32_t* idx, const int32_t* seats, float* obs) {
  VecEnv& v = *(VecEnv*)p;
  parallel_for(v.pool, n, [&](int k) {
    write_obs(v.envs[idx[k]].g, seats[k], obs + (size_t)k * OBS_DIM);
  });
}

// The same positions seen by another seat: a uniformly random living seat other than the decider (used to
// train the forecast to agree whoever is looking). seat[k] gets the seat chosen.
API void venv_obs_other(void* p, int n, const int32_t* idx, const uint64_t* rnd, float* obs, int32_t* seat) {
  VecEnv& v = *(VecEnv*)p;
  parallel_for(v.pool, n, [&](int k) {
    const Game& g = v.envs[idx[k]].g;
    int d = decider(g), cand[MAXP], m = 0;
    for (int s = 0; s < g.np; s++)
      if (s != d && g.P[s].alive) cand[m++] = s;
    int s = m ? cand[rnd[k] % (uint64_t)m] : std::max(d, 0);
    seat[k] = s;
    write_obs(g, s, obs + (size_t)k * OBS_DIM);
  });
}

API void venv_trade_counts(void* p, int n, const int32_t* idx, int32_t* counts) {
  VecEnv& v = *(VecEnv*)p;
  for (int k = 0; k < n; k++) counts[k] = (int)v.envs[idx[k]].cands.size();
}

// For each env in a trade window: the no-trade state, then each candidate, all from the proposer's view.
// offsets[k] is where env k's block starts (in rows); desc has one row per candidate.
API void venv_trade_obs(void* p, int n, const int32_t* idx, const int32_t* offsets, float* obs, int32_t* desc) {
  VecEnv& v = *(VecEnv*)p;
  parallel_for(v.pool, n, [&](int k) {
    const Env& e = v.envs[idx[k]];
    const Game& g = e.g;
    int me = g.cur, row = offsets[k];
    Game h;
    state_without_trade(g, h);
    write_obs(h, me, obs + (size_t)row * OBS_DIM);
    for (size_t c = 0; c < e.cands.size(); c++) {
      const Trade& t = e.cands[c];
      state_with_trade(g, t, h);
      write_obs(h, me, obs + (size_t)(row + 1 + c) * OBS_DIM);
      int32_t* d = desc + (size_t)(row - k + c) * DESC_DIM;
      d[0] = t.partner;
      d[1] = (t.partner - me + g.np) % g.np;
      d[2] = t.cash;
      d[3] = __builtin_popcount(t.give);
      d[4] = __builtin_popcount(t.get);
      d[5] = (int32_t)t.give;
      d[6] = (int32_t)t.get;
    }
  });
}

// For each env waiting on a response: [rejected, accepted] states from the partner's view.
API void venv_respond_obs(void* p, int n, const int32_t* idx, float* obs) {
  VecEnv& v = *(VecEnv*)p;
  parallel_for(v.pool, n, [&](int k) {
    const Game& g = v.envs[idx[k]].g;
    int me = g.offer.partner;
    Game h;
    state_without_trade(g, h);
    write_obs(h, me, obs + (size_t)(2 * k) * OBS_DIM);
    state_with_trade(g, g.offer, h);
    write_obs(h, me, obs + (size_t)(2 * k + 1) * OBS_DIM);
  });
}

API void venv_offer(void* p, int i, int32_t* out) {
  const Game& g = ((VecEnv*)p)->envs[i].g;
  out[0] = g.offer.proposer;
  out[1] = g.offer.partner;
  out[2] = g.offer.cash;
  out[3] = (int32_t)g.offer.give;
  out[4] = (int32_t)g.offer.get;
}

API void venv_get_bytes(void* p, int i, uint8_t* out) {
  std::memcpy(out, &((VecEnv*)p)->envs[i].g, sizeof(Game));
}
API void venv_set_bytes(void* p, int i, const uint8_t* in) {
  std::memcpy(&((VecEnv*)p)->envs[i].g, in, sizeof(Game));
}
API void venv_set_ctrl(void* p, int i, const int32_t* ctrl) {
  Env& e = ((VecEnv*)p)->envs[i];
  for (int s = 0; s < MAXP; s++) {
    e.ctrl[s] = (int8_t)ctrl[s];
    e.g.style[s] = seat_style(*(VecEnv*)p, e.ctrl[s]);
  }
}
API void venv_show_styles(void* p, int on) { ((VecEnv*)p)->show_styles = on != 0; }
// Re-run the internal advance (after set_bytes or set_ctrl).
API void venv_advance(void* p, int n, const int32_t* idx) {
  VecEnv& v = *(VecEnv*)p;
  parallel_for(v.pool, n, [&](int k) { advance(v.envs[idx[k]]); });
}

// Final per-seat summary for each listed env: winner flag, net worth, alive, elimination order.
API void venv_final(void* p, int n, const int32_t* idx, int32_t* out) {
  VecEnv& v = *(VecEnv*)p;
  for (int k = 0; k < n; k++) {
    const Game& g = v.envs[idx[k]].g;
    int32_t* o = out + k * MAXP * 4;
    for (int s = 0; s < MAXP; s++) {
      o[s * 4 + 0] = (s < g.np && g.winner == s);
      o[s * 4 + 1] = (s < g.np && g.P[s].alive) ? net_worth(g, s) : 0;
      o[s * 4 + 2] = s < g.np ? g.P[s].alive : 0;
      int ord = -1;
      for (int j = 0; j < MAXP; j++)
        if (g.elim_order[j] == s) ord = j;
      o[s * 4 + 3] = ord;
    }
  }
}

// ------------------------------------------------------------------------------------------ snapshots

inline void snapshot(const Game& g, int32_t* o) {
  std::memset(o, 0, sizeof(int32_t) * SNAP_DIM);
  o[0] = g.np;
  o[1] = g.cur;
  o[2] = g.phase;
  o[3] = g.round;
  o[4] = g.turn;
  o[5] = g.winner;
  o[6] = g.by_cap;
  o[7] = g.last_roll;
  o[8] = g.doubles;
  o[9] = g.bank_houses;
  o[10] = g.bank_hotels;
  o[11] = g.auc_prop;
  o[12] = g.stat_trades;
  o[13] = g.n_debts ? g.debts[0].debtor : -1;
  o[14] = g.n_debts ? g.debts[0].amount : 0;
  o[15] = g.offer.proposer;
  o[16] = g.offer.partner;
  o[17] = g.offer.cash;
  o[18] = (int32_t)g.offer.give;
  o[19] = (int32_t)g.offer.get;
  o[20] = g.deck_left[0];
  o[21] = g.deck_left[1];
  o[22] = g.card_deck;
  o[23] = decider(g);
  int32_t* pl = o + 32;
  for (int s = 0; s < MAXP; s++) {
    pl[s * 8 + 0] = g.P[s].cash;
    pl[s * 8 + 1] = g.P[s].pos;
    pl[s * 8 + 2] = g.P[s].alive;
    pl[s * 8 + 3] = g.P[s].in_jail;
    pl[s * 8 + 4] = g.P[s].jail_turns;
    pl[s * 8 + 5] = g.P[s].passes;
    pl[s * 8 + 6] = s < g.np && g.P[s].alive ? net_worth(g, s) : 0;
    pl[s * 8 + 7] = s < g.np && g.P[s].alive ? liquidation(g, s) : 0;
  }
  int32_t* sp = pl + MAXP * 8;
  for (int x = 0; x < N_SPACES; x++) {
    sp[x * 3 + 0] = g.owner[x];
    sp[x * 3 + 1] = g.houses[x];
    sp[x * 3 + 2] = g.mortgaged[x];
  }
}

API void venv_snapshot(void* p, int i, int32_t* out) { snapshot(((VecEnv*)p)->envs[i].g, out); }

// ------------------------------------------------------------------------------------------ single games

API void* game_new(int np, uint64_t seed, int round_cap, int trades_on) {
  Game* g = new Game;
  reset_game(*g, np, round_cap, trades_on != 0);
  g->cur = (int8_t)(seed % (uint64_t)np);
  return g;
}
API void game_free(void* p) { delete (Game*)p; }
API void game_copy(void* dst, const void* src) { *(Game*)dst = *(const Game*)src; }
API void game_get_bytes(const void* p, uint8_t* out) { std::memcpy(out, p, sizeof(Game)); }
API void game_set_bytes(void* p, const uint8_t* in) { std::memcpy(p, in, sizeof(Game)); }
API void game_snapshot(const void* p, int32_t* out) { snapshot(*(const Game*)p, out); }
API int game_phase(const void* p) { return ((const Game*)p)->phase; }
API int game_decider(const void* p) { return decider(*(const Game*)p); }
API int game_kind(const void* p) { return decision_kind(*(const Game*)p); }
API int game_is_chance(const void* p) { return is_chance(*(const Game*)p); }
API int game_winner(const void* p) { return ((const Game*)p)->winner; }
API void game_obs(const void* p, int me, float* out) { write_obs(*(const Game*)p, me, out); }
API int game_legal(const void* p, uint8_t* mask) { return legal_mask(*(const Game*)p, mask); }
API void game_apply(void* p, int a) { apply_action(*(Game*)p, a); }
API int game_outcomes(const void* p, int32_t* code, double* prob) {
  int c[N_CARDS + N_ROLL_OUTCOMES];
  int n = chance_outcomes(*(const Game*)p, c, prob);
  for (int i = 0; i < n; i++) code[i] = c[i];
  return n;
}
API void game_apply_outcome(void* p, int code) { apply_outcome(*(Game*)p, code); }
API int game_net_worth(const void* p, int s) { return net_worth(*(const Game*)p, s); }
API int game_trades(const void* p, int32_t* desc) {
  std::vector<Trade> c;
  gen_trades(*(const Game*)p, c);
  for (size_t k = 0; k < c.size(); k++) {
    int32_t* d = desc + k * DESC_DIM;
    d[0] = c[k].partner;
    d[1] = (c[k].partner - c[k].proposer + ((const Game*)p)->np) % ((const Game*)p)->np;
    d[2] = c[k].cash;
    d[3] = __builtin_popcount(c[k].give);
    d[4] = __builtin_popcount(c[k].get);
    d[5] = (int32_t)c[k].give;
    d[6] = (int32_t)c[k].get;
  }
  return (int)c.size();
}
// Propose candidate k (or -1), or respond (phase RESPOND: k = 1 accept).
API void game_trade_choice(void* p, int k) {
  Game& g = *(Game*)p;
  if (g.phase == PH_TRADE) {
    std::vector<Trade> c;
    gen_trades(g, c);
    apply_proposal(g, (k >= 0 && k < (int)c.size()) ? &c[k] : nullptr);
  } else if (g.phase == PH_RESPOND) {
    apply_response(g, k != 0);
  }
}
API int game_bot_action(const void* p, int kind, uint64_t seed) {
  uint64_t rng = seed;
  return bot_action(*(const Game*)p, kind, rng);
}


// Test hooks: read or write one field of a single game, and query rent.
enum DebugField {
  DF_OWNER = 0, DF_HOUSES, DF_MORTGAGED, DF_CASH, DF_POS, DF_CUR, DF_PHASE, DF_IN_JAIL, DF_BANK_HOUSES,
  DF_BANK_HOTELS, DF_LAST_ROLL, DF_ALIVE, DF_JAIL_TURNS, DF_DOUBLES, DF_PASSES, DF_REROLL, DF_ROUND
};
API void game_debug_set(void* p, int field, int i, int v) {
  Game& g = *(Game*)p;
  switch (field) {
    case DF_OWNER: g.owner[i] = (int8_t)v; break;
    case DF_HOUSES: g.houses[i] = (int8_t)v; break;
    case DF_MORTGAGED: g.mortgaged[i] = (int8_t)v; break;
    case DF_CASH: g.P[i].cash = v; break;
    case DF_POS: g.P[i].pos = (int8_t)v; break;
    case DF_CUR: g.cur = (int8_t)v; break;
    case DF_PHASE: g.phase = (int8_t)v; break;
    case DF_IN_JAIL: g.P[i].in_jail = (int8_t)v; break;
    case DF_BANK_HOUSES: g.bank_houses = (int8_t)v; break;
    case DF_BANK_HOTELS: g.bank_hotels = (int8_t)v; break;
    case DF_LAST_ROLL: g.last_roll = (int8_t)v; break;
    case DF_ALIVE: g.P[i].alive = (int8_t)v; break;
    case DF_JAIL_TURNS: g.P[i].jail_turns = (int8_t)v; break;
    case DF_DOUBLES: g.doubles = (int8_t)v; break;
    case DF_PASSES: g.P[i].passes = (int8_t)v; break;
    case DF_REROLL: g.reroll = (int8_t)v; break;
    case DF_ROUND: g.round = (int16_t)v; break;
  }
}
API int game_debug_get(const void* p, int field, int i) {
  const Game& g = *(const Game*)p;
  switch (field) {
    case DF_OWNER: return g.owner[i];
    case DF_HOUSES: return g.houses[i];
    case DF_MORTGAGED: return g.mortgaged[i];
    case DF_CASH: return g.P[i].cash;
    case DF_POS: return g.P[i].pos;
    case DF_CUR: return g.cur;
    case DF_PHASE: return g.phase;
    case DF_IN_JAIL: return g.P[i].in_jail;
    case DF_BANK_HOUSES: return g.bank_houses;
    case DF_BANK_HOTELS: return g.bank_hotels;
    case DF_LAST_ROLL: return g.last_roll;
    case DF_ALIVE: return g.P[i].alive;
    case DF_JAIL_TURNS: return g.P[i].jail_turns;
    case DF_DOUBLES: return g.doubles;
    case DF_PASSES: return g.P[i].passes;
    case DF_REROLL: return g.reroll;
    case DF_ROUND: return g.round;
  }
  return 0;
}
API int game_rent(const void* p, int pos, int dice, int mode) { return rent_at(*(const Game*)p, pos, dice, mode); }

// Observation for valuing a state with the network: the decider's view, with a trade window seen as closed
// without a deal (the states the value head is trained and queried on). Returns the seat it is relative to.
API int game_value_obs(const void* p, float* out) {
  const Game& g = *(const Game*)p;
  Game h = g;
  if (g.phase == PH_TRADE || g.phase == PH_RESPOND) state_without_trade(g, h);
  int d = decider(g);
  if (d < 0) d = 0;
  write_obs(h, d, out);
  return d;
}

// ------------------------------------------------------------------------------------------ luck

// Luck accounting. A chance event (a roll or a card) is expanded exactly: every outcome is applied and
// followed through forced moves to the next decision (a trade window counts), the end of the game, or a
// further chance event, which is expanded in turn. The network values every leaf; the luck of the event
// is the value of what happened minus the probability-weighted value of everything that could have.

API void venv_chance_log(void* p, int on) {
  for (Env& e : ((VecEnv*)p)->envs) {
    e.clog_on = on != 0;
    e.clog.clear();
  }
}
API int venv_chance_log_count(void* p, int i) { return (int)(((VecEnv*)p)->envs[i].clog.size() / CLOG_ENTRY); }
// Copy env i's log out (states, outcome codes) and clear it.
API void venv_chance_log_take(void* p, int i, uint8_t* games, int32_t* codes) {
  Env& e = ((VecEnv*)p)->envs[i];
  int n = (int)(e.clog.size() / CLOG_ENTRY);
  for (int k = 0; k < n; k++) {
    std::memcpy(games + (size_t)k * sizeof(Game), &e.clog[(size_t)k * CLOG_ENTRY], sizeof(Game));
    std::memcpy(codes + k, &e.clog[(size_t)k * CLOG_ENTRY + sizeof(Game)], 4);
  }
  e.clog.clear();
}

constexpr int LUCK_DEPTH = 4;

inline int settle_luck(Game& g) {  // 0 decision, 1 chance, 2 over
  for (int guard = 0; guard < 10000; guard++) {
    if (g.phase == PH_OVER) return 2;
    if (is_chance(g)) return 1;
    // A trade window, or the mover's end of turn (even with nothing left to do), is where the event ends:
    // looking past it would expand the next player's roll too.
    if (g.phase == PH_TRADE || g.phase == PH_RESPOND || g.phase == PH_MANAGE) return 0;
    uint8_t m[NUM_ACTIONS];
    int n = legal_mask(g, m);
    if (n != 1) return 0;
    for (int a = 0; a < NUM_ACTIONS; a++)
      if (m[a]) {
        apply_action(g, a);
        break;
      }
  }
  return 0;
}

inline bool luck_expand(const Game& g, double p, int top, int depth, std::vector<LuckLeaf>& out, int cap,
                        std::vector<int32_t>* codes) {
  int code[N_CARDS + N_ROLL_OUTCOMES];
  double prob[N_CARDS + N_ROLL_OUTCOMES];
  int n = chance_outcomes(g, code, prob);
  for (int i = 0; i < n; i++) {
    if (codes) codes->push_back(code[i]);
    Game c = g;
    apply_outcome(c, code[i]);
    int s = settle_luck(c);
    int t = depth == 0 ? i : top;
    if (s == 1 && depth + 1 < LUCK_DEPTH) {
      if (!luck_expand(c, p * prob[i], t, depth + 1, out, cap, nullptr)) return false;
    } else {
      if ((int)out.size() >= cap) return false;
      out.push_back({c, p * prob[i], t});
    }
  }
  return true;
}

// Expand n chance states (raw bytes). counts[i] = leaves of event i (0 if it was too big to expand);
// ntop[i] = first-level outcomes. Leaves stay in the VecEnv until luck_fill.
API void venv_luck_expand(void* p, int n, const uint8_t* games, int cap, int32_t* counts, int32_t* ntop) {
  VecEnv& v = *(VecEnv*)p;
  v.luck.assign(n, {});
  v.luck_codes.assign(n, {});
  parallel_for(v.pool, n, [&](int i) {
    Game g;
    std::memcpy(&g, games + (size_t)i * sizeof(Game), sizeof(Game));
    bool ok = is_chance(g) && luck_expand(g, 1.0, 0, 0, v.luck[i], cap, &v.luck_codes[i]);
    if (!ok) {
      v.luck[i].clear();
      v.luck_codes[i].clear();
    }
    counts[i] = (int)v.luck[i].size();
    ntop[i] = (int)v.luck_codes[i].size();
  });
}

// Write the leaves of the last expansion, event i's from row offsets[i]: observation (leaf decider's view;
// a trade window is seen as the window closing without a deal), decider, probability, first-level outcome
// index, winner (-1 unless the game ended). codes[i * 32 + j] = code of first-level outcome j.
API void venv_luck_fill(void* p, const int32_t* offsets, float* obs, int32_t* dec, float* prob, int32_t* top,
                        int32_t* winner, int32_t* codes) {
  VecEnv& v = *(VecEnv*)p;
  int n = (int)v.luck.size();
  parallel_for(v.pool, n, [&](int i) {
    for (size_t j = 0; j < v.luck_codes[i].size() && j < 32; j++) codes[i * 32 + j] = v.luck_codes[i][j];
    for (size_t j = 0; j < v.luck[i].size(); j++) {
      const LuckLeaf& L = v.luck[i][j];
      size_t r = (size_t)offsets[i] + j;
      Game h = L.g;
      if (h.phase == PH_TRADE) state_without_trade(L.g, h);
      int d = decider(L.g);
      if (d < 0) d = 0;
      write_obs(h, d, obs + r * OBS_DIM);
      dec[r] = d;
      prob[r] = (float)L.p;
      top[r] = L.top;
      winner[r] = L.g.phase == PH_OVER ? L.g.winner : -1;
    }
  });
}

#include "search.h"
