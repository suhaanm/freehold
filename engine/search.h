// Search: Gumbel tree search with chance nodes, for any number of players.
//
// Each tree starts at a position where one player must decide. The root samples up to k candidate
// actions with Gumbel noise on the network's prior and splits the simulation budget among them by
// sequential halving. Below the root:
//   decision nodes pick a child by PUCT on the deciding player's own chance of winning;
//   chance nodes (dice, cards) pick the outcome whose share of visits lags its probability most, so the
//   visits follow the exact odds instead of a sampled roll.
// A leaf asks the network for its forecast: one probability per seat. Values are backed up as vectors,
// so every player is judged by its own share (max^n). Trades are not searched: inside the tree the trade
// window passes without a deal.
//
// Many trees run at once. Python collects leaves from all of them into one batch, evaluates the batch
// and feeds it back.
#pragma once
#include <cmath>
#include <vector>

struct SChild {
  int32_t key;   // action (decision) or outcome code (chance)
  float prior;   // policy prior, or outcome probability
  int32_t node;  // -1 until visited
  int32_t n, vl;
  double w[MAXP];
};

enum SType : int8_t { S_LEAF = 0, S_DECISION = 1, S_CHANCE = 2, S_TERMINAL = 3, S_PENDING = 4 };

struct SNode {
  Game g;
  int8_t type, decider;
  int32_t first, nchild;
  int32_t n;
  double w[MAXP];
};

struct SearchCfg {
  int sims = 64;
  int k = 8;
  double tau = 0.03;     // improved policy: softmax(logit + q / tau)
  double c_puct = 1.5;
  int leaves = 4;        // most leaves in flight per tree
  int greedy = 0;        // final pick without Gumbel noise
};

struct Tree {
  std::vector<SNode> nodes;
  std::vector<SChild> ch;
  std::vector<int32_t> cand;     // remaining root candidates (indices into ch)
  std::vector<double> gumbel;    // per root child
  std::vector<int32_t> schedule; // root children to simulate, in order
  int sched_pos = 0, phase = 0, phases = 1, inflight = 0, done = 0, budget = 0;
  int finished = 0;
  uint64_t rng = 1;
  double root_w[MAXP];
  // leaves waiting for the network
  std::vector<std::vector<int32_t>> paths;
  std::vector<int32_t> leaf_nodes;
};

struct SearchPool {
  std::vector<Tree> trees;
  SearchCfg cfg;
  Pool pool;
  std::vector<int32_t> leaf_tree, leaf_slot;  // flat leaf list of the last collect
  explicit SearchPool(int threads) : pool(threads) {}
};

// Run deterministic steps until a chance event, a real decision or the end. No trades inside search.
inline int settle_node(Game& g) {
  for (int guard = 0; guard < 10000; guard++) {
    if (g.phase == PH_OVER) return S_TERMINAL;
    if (is_chance(g)) return S_CHANCE;
    if (g.phase == PH_TRADE) {
      apply_proposal(g, nullptr);
      continue;
    }
    if (g.phase == PH_RESPOND) {
      apply_response(g, false);
      continue;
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
    return S_LEAF;
  }
  end_by_cap(g);
  return S_TERMINAL;
}

inline int new_node(Tree& T, const Game& g) {
  SNode nd;
  nd.g = g;
  nd.g.trades_on = 0;
  nd.type = (int8_t)settle_node(nd.g);
  nd.decider = (int8_t)decider(nd.g);
  nd.first = nd.nchild = 0;
  nd.n = 0;
  for (int p = 0; p < MAXP; p++) nd.w[p] = 0;
  T.nodes.push_back(nd);
  int id = (int)T.nodes.size() - 1;
  if (nd.type == S_CHANCE) {
    int code[N_CARDS + N_ROLL_OUTCOMES];
    double prob[N_CARDS + N_ROLL_OUTCOMES];
    int n = chance_outcomes(T.nodes[id].g, code, prob);
    T.nodes[id].first = (int)T.ch.size();
    T.nodes[id].nchild = n;
    for (int i = 0; i < n; i++) {
      SChild c{code[i], (float)prob[i], -1, 0, 0, {0, 0, 0, 0}};
      T.ch.push_back(c);
    }
  }
  return id;
}

inline void terminal_value(const Game& g, double* v) {
  for (int p = 0; p < MAXP; p++) v[p] = (p == g.winner) ? 1.0 : 0.0;
}

// Expand a leaf with the network's output: logits over actions, win probabilities by relative seat.
inline void expand(Tree& T, int id, const float* logits, const float* win_rel, double* v_abs) {
  SNode& nd = T.nodes[id];
  const Game& g = nd.g;
  for (int p = 0; p < MAXP; p++) v_abs[p] = 0;
  for (int r = 0; r < g.np; r++) v_abs[(nd.decider + r) % g.np] = win_rel[r];
  uint8_t m[NUM_ACTIONS];
  legal_mask(g, m);
  double mx = -1e30, z = 0;
  for (int a = 0; a < NUM_ACTIONS; a++)
    if (m[a]) mx = std::max(mx, (double)logits[a]);
  for (int a = 0; a < NUM_ACTIONS; a++)
    if (m[a]) z += std::exp(logits[a] - mx);
  int first = (int)T.ch.size(), n = 0;
  for (int a = 0; a < NUM_ACTIONS; a++) {
    if (!m[a]) continue;
    SChild c{a, (float)(std::exp(logits[a] - mx) / z), -1, 0, 0, {0, 0, 0, 0}};
    T.ch.push_back(c);
    n++;
  }
  SNode& nd2 = T.nodes[id];
  nd2.first = first;
  nd2.nchild = n;
  nd2.type = S_DECISION;
}

inline int select_decision(const Tree& T, int id, const SearchCfg& cfg) {
  const SNode& nd = T.nodes[id];
  int d = nd.decider;
  double fpu = nd.n > 0 ? nd.w[d] / nd.n : 0.5;
  double sq = std::sqrt((double)std::max(1, nd.n));
  int best = -1;
  double bv = -1e30;
  for (int i = 0; i < nd.nchild; i++) {
    const SChild& c = T.ch[nd.first + i];
    int nn = c.n + c.vl;
    double q = nn > 0 ? c.w[d] / nn : fpu;
    double s = q + cfg.c_puct * c.prior * sq / (1 + nn);
    if (s > bv) bv = s, best = nd.first + i;
  }
  return best;
}

inline int select_chance(const Tree& T, int id) {
  const SNode& nd = T.nodes[id];
  int total = 0;
  for (int i = 0; i < nd.nchild; i++) total += T.ch[nd.first + i].n + T.ch[nd.first + i].vl;
  int best = -1;
  double bv = -1e30;
  for (int i = 0; i < nd.nchild; i++) {
    const SChild& c = T.ch[nd.first + i];
    double s = c.prior - (double)(c.n + c.vl) / (total + 1);
    if (s > bv) bv = s, best = nd.first + i;
  }
  return best;
}

inline void backup(Tree& T, const std::vector<int32_t>& path, const double* v) {
  for (int c : path) {
    SChild& e = T.ch[c];
    e.vl--;
    e.n++;
    for (int p = 0; p < MAXP; p++) e.w[p] += v[p];
  }
  // node statistics along the path (root plus every child node reached)
  T.nodes[0].n++;
  for (int p = 0; p < MAXP; p++) T.nodes[0].w[p] += v[p];
  for (int c : path) {
    int nd = T.ch[c].node;
    if (nd < 0) continue;
    T.nodes[nd].n++;
    for (int p = 0; p < MAXP; p++) T.nodes[nd].w[p] += v[p];
  }
}

inline void undo_path(Tree& T, const std::vector<int32_t>& path) {
  for (int c : path) T.ch[c].vl--;
}

// --- root: Gumbel candidates and sequential halving

inline double root_score(const Tree& T, int c, const SearchCfg& cfg, bool with_noise) {
  const SChild& e = T.ch[c];
  int d = T.nodes[0].decider;
  double q = e.n > 0 ? e.w[d] / e.n : T.root_w[d];
  return (with_noise ? T.gumbel[c - T.nodes[0].first] : 0.0) + std::log(std::max(1e-12f, e.prior)) + q / cfg.tau;
}

inline void plan_phase(Tree& T, const SearchCfg& cfg) {
  int m = (int)T.cand.size();
  int left_phases = std::max(1, T.phases - T.phase);
  int remaining = T.budget - T.done - T.inflight;
  int per = std::max(1, remaining / (left_phases * m));
  if (m == 1) per = std::max(0, remaining);
  T.schedule.clear();
  T.sched_pos = 0;
  for (int r = 0; r < per; r++)
    for (int c : T.cand) T.schedule.push_back(c);
}

inline void next_phase(Tree& T, const SearchCfg& cfg) {
  std::vector<int32_t>& c = T.cand;
  std::sort(c.begin(), c.end(), [&](int a, int b) { return root_score(T, a, cfg, true) > root_score(T, b, cfg, true); });
  if (c.size() > 1) c.resize((c.size() + 1) / 2);
  T.phase++;
  plan_phase(T, cfg);
}

inline void init_root(Tree& T, const Game& g, const SearchCfg& cfg, uint64_t seed, const float* logits,
                      const float* win_rel) {
  T.nodes.clear();
  T.ch.clear();
  T.paths.clear();
  T.leaf_nodes.clear();
  T.rng = seed;
  T.done = T.inflight = T.phase = T.finished = 0;
  int id = new_node(T, g);
  double v[MAXP];
  expand(T, id, logits, win_rel, v);
  for (int p = 0; p < MAXP; p++) T.root_w[p] = v[p];
  SNode& r = T.nodes[0];
  T.gumbel.assign(r.nchild, 0.0);
  for (int i = 0; i < r.nchild; i++) {
    double u = std::max(1e-12, rand_unit(T.rng));
    T.gumbel[i] = cfg.greedy ? 0.0 : -std::log(-std::log(u));
  }
  std::vector<int32_t> all(r.nchild);
  for (int i = 0; i < r.nchild; i++) all[i] = r.first + i;
  std::sort(all.begin(), all.end(), [&](int a, int b) {
    return T.gumbel[a - r.first] + std::log(std::max(1e-12f, T.ch[a].prior)) >
           T.gumbel[b - r.first] + std::log(std::max(1e-12f, T.ch[b].prior));
  });
  int k = std::min<int>(cfg.k, r.nchild);
  T.cand.assign(all.begin(), all.begin() + k);
  T.phases = std::max(1, (int)std::ceil(std::log2((double)k)));
  T.budget = cfg.sims;
  if (k <= 1) T.budget = 0;
  plan_phase(T, cfg);
}

// One simulation: descend from the root to a leaf. Returns 1 if a leaf needs the network.
inline int simulate(Tree& T, const SearchCfg& cfg) {
  if (T.sched_pos >= (int)T.schedule.size()) return 0;
  std::vector<int32_t> path;
  int c = T.schedule[T.sched_pos++];
  for (int depth = 0; depth < 200; depth++) {
    SChild& e = T.ch[c];
    e.vl++;
    path.push_back(c);
    if (e.node < 0) {
      int parent_node = -1;
      // find the state to step from: the node owning this child
      // (children are stored contiguously after their parent's expansion, so walk the path)
      if (path.size() == 1) parent_node = 0;
      else parent_node = T.ch[path[path.size() - 2]].node;
      Game g = T.nodes[parent_node].g;
      if (T.nodes[parent_node].type == S_CHANCE) apply_outcome(g, e.key);
      else apply_action(g, e.key);
      int id = new_node(T, g);
      T.ch[c].node = id;
    }
    int id = T.ch[c].node;
    SNode& nd = T.nodes[id];
    if (nd.type == S_TERMINAL) {
      double v[MAXP];
      terminal_value(nd.g, v);
      backup(T, path, v);
      T.done++;
      return 2;
    }
    if (nd.type == S_LEAF) {
      nd.type = S_PENDING;
      T.paths.push_back(path);
      T.leaf_nodes.push_back(id);
      T.inflight++;
      return 1;
    }
    if (nd.type == S_PENDING) {  // another simulation is already waiting on this leaf
      undo_path(T, path);
      T.sched_pos--;
      return -1;
    }
    c = nd.type == S_CHANCE ? select_chance(T, id) : select_decision(T, id, cfg);
  }
  undo_path(T, path);
  return 0;
}

// Collect up to cfg.leaves leaves from this tree. Advances phases when a phase is fully backed up.
inline void collect_tree(Tree& T, const SearchCfg& cfg) {
  T.paths.clear();
  T.leaf_nodes.clear();
  if (T.finished) return;
  for (int guard = 0; guard < 4 * cfg.leaves + 64; guard++) {
    if ((int)T.leaf_nodes.size() >= cfg.leaves) break;
    if (T.done + T.inflight >= T.budget) break;
    if (T.sched_pos >= (int)T.schedule.size()) {
      if (T.inflight > 0) break;  // wait for this phase's leaves before ranking
      if ((int)T.cand.size() <= 1) {  // one candidate left: the decision is made
        T.budget = T.done + T.inflight;
        break;
      } else {
        next_phase(T, cfg);
      }
      continue;
    }
    int r = simulate(T, cfg);
    if (r == -1) break;
  }
  if (T.leaf_nodes.empty() && T.inflight == 0 && T.done + T.inflight >= T.budget) T.finished = 1;
}

inline void feed_tree(Tree& T, int slot, const float* logits, const float* win_rel) {
  int id = T.leaf_nodes[slot];
  double v[MAXP];
  expand(T, id, logits, win_rel, v);
  backup(T, T.paths[slot], v);
  T.inflight--;
  T.done++;
}

// Results: chosen action, improved policy over all actions, root Q (decider's share) per action, visits.
inline int tree_result(Tree& T, const SearchCfg& cfg, float* pi, float* q, int32_t* visits) {
  const SNode& r = T.nodes[0];
  int d = r.decider;
  std::fill(pi, pi + NUM_ACTIONS, 0.f);
  std::fill(q, q + NUM_ACTIONS, -1.f);
  std::fill(visits, visits + NUM_ACTIONS, 0);
  double mx = -1e30;
  std::vector<double> s(r.nchild);
  for (int i = 0; i < r.nchild; i++) {
    const SChild& e = T.ch[r.first + i];
    double qa = e.n > 0 ? e.w[d] / e.n : T.root_w[d];
    s[i] = std::log(std::max(1e-12f, e.prior)) + qa / cfg.tau;
    mx = std::max(mx, s[i]);
    q[e.key] = e.n > 0 ? (float)(e.w[d] / e.n) : -1.f;
    visits[e.key] = e.n;
  }
  double z = 0;
  for (int i = 0; i < r.nchild; i++) z += std::exp(s[i] - mx);
  for (int i = 0; i < r.nchild; i++) pi[T.ch[r.first + i].key] = (float)(std::exp(s[i] - mx) / z);
  int best = T.cand.empty() ? r.first : T.cand[0];
  double bv = -1e30;
  for (int c : T.cand) {
    double sc = root_score(T, c, cfg, !cfg.greedy);
    if (sc > bv) bv = sc, best = c;
  }
  return T.ch[best].key;
}

// ------------------------------------------------------------------------------------------ API

API void* search_create(int threads) { return new SearchPool(std::max(1, threads)); }
API void search_free(void* p) { delete (SearchPool*)p; }
API int search_tree_count(void* p) { return (int)((SearchPool*)p)->trees.size(); }

API void search_config(void* p, int sims, int k, double tau, double c_puct, int leaves, int greedy) {
  SearchCfg& c = ((SearchPool*)p)->cfg;
  c.sims = sims;
  c.k = k;
  c.tau = tau;
  c.c_puct = c_puct;
  c.leaves = leaves;
  c.greedy = greedy;
}

// Write the root observations (decider's view) and masks for n games given as raw bytes.
API void search_root_obs(void* p, int n, const uint8_t* games, float* obs, uint8_t* mask) {
  SearchPool& S = *(SearchPool*)p;
  parallel_for(S.pool, n, [&](int i) {
    Game g;
    std::memcpy(&g, games + (size_t)i * sizeof(Game), sizeof(Game));
    write_obs(g, decider(g), obs + (size_t)i * OBS_DIM);
    legal_mask(g, mask + (size_t)i * NUM_ACTIONS);
  });
}

// Start one tree per game with the network's output at each root.
API void search_start(void* p, int n, const uint8_t* games, const float* logits, const float* win,
                      const uint64_t* seeds) {
  SearchPool& S = *(SearchPool*)p;
  S.trees.resize(n);
  parallel_for(S.pool, n, [&](int i) {
    Game g;
    std::memcpy(&g, games + (size_t)i * sizeof(Game), sizeof(Game));
    init_root(S.trees[i], g, S.cfg, seeds[i], logits + (size_t)i * NUM_ACTIONS, win + (size_t)i * MAXP);
  });
}

// Gather leaves from every unfinished tree. Returns how many; their observations and masks are written
// to obs/mask (at most cap rows). Returns -1 when every tree has finished.
API int search_collect(void* p, int cap, float* obs, uint8_t* mask) {
  SearchPool& S = *(SearchPool*)p;
  int n = (int)S.trees.size();
  parallel_for(S.pool, n, [&](int i) { collect_tree(S.trees[i], S.cfg); });
  S.leaf_tree.clear();
  S.leaf_slot.clear();
  bool all_done = true;
  for (int i = 0; i < n; i++) {
    Tree& T = S.trees[i];
    if (!T.finished) all_done = false;
    for (size_t s = 0; s < T.leaf_nodes.size(); s++) {
      if ((int)S.leaf_tree.size() >= cap) break;
      S.leaf_tree.push_back(i);
      S.leaf_slot.push_back((int)s);
    }
  }
  int m = (int)S.leaf_tree.size();
  if (m == 0 && all_done) return -1;
  parallel_for(S.pool, m, [&](int j) {
    const Tree& T = S.trees[S.leaf_tree[j]];
    const Game& g = T.nodes[T.leaf_nodes[S.leaf_slot[j]]].g;
    write_obs(g, decider(g), obs + (size_t)j * OBS_DIM);
    legal_mask(g, mask + (size_t)j * NUM_ACTIONS);
  });
  return m;
}

API void search_feed(void* p, int m, const float* logits, const float* win) {
  SearchPool& S = *(SearchPool*)p;
  // group by tree so each tree is touched by one thread
  int n = (int)S.trees.size();
  std::vector<int> start(n + 1, 0);
  for (int j = 0; j < m; j++) start[S.leaf_tree[j] + 1]++;
  for (int i = 0; i < n; i++) start[i + 1] += start[i];
  parallel_for(S.pool, n, [&](int i) {
    for (int j = start[i]; j < start[i + 1]; j++)
      feed_tree(S.trees[i], S.leaf_slot[j], logits + (size_t)j * NUM_ACTIONS, win + (size_t)j * MAXP);
  });
  for (int i = 0; i < n; i++) {  // leaves beyond cap were never sent: release them
    Tree& T = S.trees[i];
    int sent = start[i + 1] - start[i];
    for (size_t s = sent; s < T.leaf_nodes.size(); s++) {
      undo_path(T, T.paths[s]);
      T.nodes[T.leaf_nodes[s]].type = S_LEAF;
      T.inflight--;
    }
    T.leaf_nodes.clear();
    T.paths.clear();
  }
}

API void search_results(void* p, int32_t* action, float* pi, float* q, int32_t* visits, float* root_value,
                        int32_t* nodes) {
  SearchPool& S = *(SearchPool*)p;
  int n = (int)S.trees.size();
  parallel_for(S.pool, n, [&](int i) {
    Tree& T = S.trees[i];
    action[i] = tree_result(T, S.cfg, pi + (size_t)i * NUM_ACTIONS, q + (size_t)i * NUM_ACTIONS,
                            visits + (size_t)i * NUM_ACTIONS);
    const SNode& r = T.nodes[0];
    for (int s = 0; s < MAXP; s++) root_value[i * MAXP + s] = r.n > 0 ? (float)(r.w[s] / r.n) : (float)T.root_w[s];
    nodes[i] = (int)T.nodes.size();
  });
}
