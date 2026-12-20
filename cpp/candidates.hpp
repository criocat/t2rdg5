#pragma once
#include "statistics.hpp"
#include <numeric>
#include <span>
#include <unordered_map>
namespace retrieval {
using namespace std;
struct Pool {
  span<const Item> items;
  vector<Stats> stats;
  vector<Interaction> history;
  vector<int> popular;
  unordered_map<int, vector<int>> local;

  struct Past {
    int item, age, sent, saved;
  };
  struct Fan {
    int begin, end, age, sent;
  };
  unordered_map<int, vector<Past>> archived;
  unordered_map<int, vector<Fan>> fans;

  // Archived items can connect buyers but cannot be recommended.
  // Both event streams are sorted by buyer and then by time.
  void remember(int user, int begin, int end, span<Event> events, int cutoff) {
    if (events.empty() || begin == end)
      return;
    unordered_map<int, int> seen;
    auto &past = archived[user];
    for (auto e : events) {
      if (e.time >= cutoff)
        break;
      auto [it, inserted] = seen.emplace(e.item, past.size());
      if (inserted)
        past.push_back({e.item, 0, 0, 0});
      auto &x = past[it->second];
      x.age = cutoff - e.time;
      x.sent += e.kind == 2;
      x.saved += e.kind == 1;
    }
    sort(past.begin(), past.end(), [](auto &x, auto &y) {
      return x.age != y.age ? x.age < y.age : x.item < y.item;
    });
    for (auto x : past)
      fans[x.item].push_back({begin, end, x.age, x.sent});
  }

  // Find active items around the time another buyer saw the archived seed.
  void bridge(const Past &seed, int own,
              unordered_map<int, Bridge> &pool) const {
    auto &buyers = fans.at(seed.item);
    int stride = max(1, int(buyers.size()) / 300);
    float base = stride * (1 + 1.5f * seed.sent + 0.6f * seed.saved) /
                 (sqrtf(1 + buyers.size()) * (1 + seed.age / 172800.f));
    for (int j = 0; j < int(buyers.size()); j += stride) {
      auto [begin, end, age, sent] = buyers[j];
      if (begin == own)
        continue;
      auto pivot = lower_bound(history.begin() + begin, history.begin() + end,
                               age, [](auto &x, int a) { return x.age < a; }) -
                   history.begin();
      float w = base * (1 + 3 * sent * seed.sent) / sqrtf(3 + end - begin);
      for (int k = max(begin, int(pivot) - 16); k < min(end, int(pivot) + 16);
           ++k) {
        auto &x = history[k];
        int gap = abs(x.age - age);
        float affinity = w * (1 + 2 * x.messages + 0.5f * x.favorites) /
                         ((1 + gap / 3600.f) * (1 + x.age / 604800.f));
        auto &c = pool[x.item];
        c.bridge_hits++;
        c.bridge_near += gap < 1800;
        c.bridge_after += x.age < age;
        c.bridge_contacts += x.messages;
        c.bridge_saved += x.favorites;
        c.bridge_weight += affinity;
        c.bridge_best = max(c.bridge_best, affinity);
        c.bridge_intent += affinity * seed.sent;
      }
    }
  }
  explicit Pool(span<const Item> catalog)
      : items(catalog), stats(items.size()) {}
  void prepare() {
    popular.resize(items.size());
    iota(popular.begin(), popular.end(), 0);
    for (int i : popular) {
      stats[i].finish();
      local[items[i].location].push_back(i);
    }
    auto trim = [&](vector<int> &ids) {
      int k = min<int>(150, ids.size());
      partial_sort(ids.begin(), ids.begin() + k, ids.end(), [&](int a, int b) {
        return stats[a].trend != stats[b].trend
                   ? stats[a].trend > stats[b].trend
                   : a < b;
      });
      ids.resize(k);
    };
    trim(popular);
    for (auto &[_, ids] : local)
      trim(ids);
  }

  // Walk item -> other buyers -> items. Each buyer contributes once per pair.
  void expand(int seed, int anchor, int own_begin, float strength,
              unordered_map<int, Candidate> &pool) const {
    auto &s = stats[seed];
    float norm = strength / sqrtf(s.users + 1);
    int stride = max(1, s.users / 350);
    for (int j = 0; j < s.users; j += stride) {
      auto [index, begin, end] = s.buyers[j];
      if (begin == own_begin)
        continue;
      auto &source = history[index];
      float w = norm * stride / sqrtf(3 + end - begin);
      for (int k = max(begin, index - 24); k < min(end, index + 25); ++k) {
        auto &other = history[k];
        if (k == index || other.item == anchor)
          continue;
        int gap = abs(source.age - other.age);
        float v = w * (1 + 1.5f * other.messages + 0.4f * other.favorites) *
                  (1 + 2.f / (1 + gap / 900.f)) / (1 + other.age / (7.f * DAY));
        auto &c = pool[other.item];
        c.hits++;
        c.co_msg += other.messages;
        c.co_fav += other.favorites;
        c.near += gap < 1800;
        c.after += other.age < source.age;
        c.weight += v;
        float proximity = 1.f / (1 + abs(k - index) * 0.4f + gap / 1800.f);
        c.close += proximity;
        c.forward += proximity * (other.age < source.age);
        c.recent += proximity / (1 + other.age / 86400.f);
        c.pair_msg += source.messages * other.messages;
        c.pair_fav += source.favorites * other.favorites;
        float affinity = v *
                         (1 + source.messages * other.messages * 5 +
                          source.favorites * other.favorites) *
                         (0.3f + proximity * 3);
        c.intent += affinity;
        c.strongest = max(c.strongest, affinity);
        c.best = max(c.best, v);
        if (seed == anchor) {
          c.anchor_hits++;
          c.anchor_weight += v;
        }
      }
    }
  }

  // Multiple matches with the same buyer are stronger evidence than
  // unrelated co-views. Downweight very popular seeds and long histories.
  void neighbors(int begin, int end,
                 unordered_map<int, Candidate> &pool) const {
    struct Neighbor {
      int start = 0, stop = 0, count = 0, pivot = 0;
      float sim = 0;
    };
    unordered_map<int, Neighbor> buyers;
    for (int k = begin; k < min(end, begin + 25); k++) {
      auto &x = history[k];
      auto &s = stats[x.item];
      float w = (1 + 1.5f * x.messages + 0.5f * x.favorites) /
                ((1 + x.age / 259200.f) * powf(s.users + 5, 0.35f));
      int stride = max(1, s.users / 600);
      for (int j = 0; j < s.users; j += stride) {
        auto [index, b, e] = s.buyers[j];
        if (b == begin)
          continue;
        auto &y = history[index];
        auto &n = buyers[b];
        if (!n.count)
          n.pivot = index;
        n.start = b;
        n.stop = e;
        n.count++;
        n.sim += w *
                 (1 + 2 * x.messages * y.messages + x.favorites * y.favorites) /
                 (1 + y.age / 604800.f);
      }
    }
    vector<Neighbor> best;
    for (auto &[_, n] : buyers) {
      n.sim /= sqrtf(4 + n.stop - n.start);
      best.push_back(n);
    }
    int limit = min<int>(80, best.size());
    partial_sort(best.begin(), best.begin() + limit, best.end(),
                 [](auto &x, auto &y) {
                   return x.sim != y.sim ? x.sim > y.sim : x.start < y.start;
                 });
    for (int j = 0; j < limit; j++) {
      auto &n = best[j];
      for (int k = max(n.start, n.pivot - 30); k < min(n.stop, n.pivot + 31);
           k++) {
        auto &x = history[k];
        auto &c = pool[x.item];
        float w = n.sim * n.sim / (1 + abs(k - n.pivot) * 0.15f);
        c.knn += w;
        c.knn_msg += w * x.messages;
        c.knn_fav += w * x.favorites;
        c.knn_best = max(c.knn_best, w);
        c.overlap = max(c.overlap, n.count);
        c.supporters++;
        c.knn_next += w * (k < n.pivot);
      }
    }
  }
};

// One request owns its candidate set. The group index stays read-only.
struct Candidates {
  const Pool &group;
  Query q;
  int begin, end, a, loc;
  Candidates(const Pool &group, const Task &task)
      : group(group), q(task.q), begin(task.begin), end(task.end), a(q.anchor),
        loc(group.items[a].location), anchor{a, q.time, q.time},
        peak(group.stats[group.popular.front()].trend) {}

  unordered_map<int, Candidate> pool;
  unordered_map<int, int> locations;
  int messages = 0, favorites = 0, recent = 0, last_msg = 30 * DAY,
      last_fav = 30 * DAY;
  Interaction anchor;
  float peak;
  Candidate peak_values;
  float max_unseen = 0, max_trend = 0;
  // Cache scores next to item indices to avoid hash lookups during sorting.
  struct Ranked {
    int item;
    float score;
  };
  vector<Ranked> ranked;
  float popularity = 0, contacts = 0, saved = 0, age = 0;
  unordered_map<int, Bridge> extra;
  int archived_count = 0, archived_sent = 0, archived_age = 30 * DAY;

  void collect() {
    for (int i : group.popular)
      pool.try_emplace(i);
    for (int i : group.local.at(loc))
      pool.try_emplace(i);
    group.expand(a, a, begin, 1, pool);
    for (int k = begin; k < end; k++) {
      auto &x = group.history[k];
      auto &c = pool[x.item];
      c.self = k;
      c.position = k - begin + 1;
      locations[group.items[x.item].location]++;
      if (x.item == a)
        anchor = x;
      recent += x.age <= 21600;
      last_msg = min(last_msg, x.msg_age);
      last_fav = min(last_fav, x.fav_age);
      messages += x.messages;
      favorites += x.favorites;
      if (k - begin < 10 && x.item != a)
        group.expand(x.item, a, begin,
                     (0.8f + 1.4f * x.messages + 0.6f * x.favorites) /
                         (1 + (k - begin) * 0.20f + x.age / 172800.f),
                     pool);
    }
    group.neighbors(begin, end, pool);
  }
  void select(int limit) {
    // Normalize before truncation so training and inference see the same
    // feature values for the first 100 rows even when the pool is wider.
    ranked.reserve(pool.size());
    for (auto &[i, c] : pool) {
      if (i == a || (c.self >= 0 && group.history[c.self].messages))
        continue;
      auto &s = group.stats[i];
      c.similarity = c.weight / powf(2 + s.users, 0.4f);
      float geo =
          (group.items[i].location == loc ? 2.f : 1) +
          2.f * locations[group.items[i].location] / max(1, end - begin);
      float conversion = (2 + s.messages + 2.f * s.msg_week) / (30 + s.users);
      c.score =
          geo *
          (c.similarity * 4 + c.intent * 5 / powf(3 + s.users, 0.3f) +
           0.7f * s.trend / peak + 6.f * (c.knn + 3 * c.knn_msg + c.knn_fav)) *
          (0.6f + sqrtf(conversion) * 2) * (1 + 2.f * s.six / (2 + s.week));
      if (c.self >= 0) {
        auto &x = group.history[c.self];
        c.score +=
            30 * (1 + 3 * x.favorites + x.views * 0.5f) / (1 + x.age / 86400.f);
      }
      ranked.push_back({i, c.score});
      if (c.self < 0)
        max_unseen = max(max_unseen, c.score);
      max_trend = max(max_trend, s.trend);
      peak_values.knn = max(peak_values.knn, c.knn);
      peak_values.knn_msg = max(peak_values.knn_msg, c.knn_msg);
      peak_values.supporters = max(peak_values.supporters, c.supporters);
      peak_values.intent = max(peak_values.intent, c.intent);
      peak_values.weight = max(peak_values.weight, c.weight);
      peak_values.anchor_weight =
          max(peak_values.anchor_weight, c.anchor_weight);
      peak_values.hits = max(peak_values.hits, c.hits);
    }
    int n = min<int>(limit, ranked.size());
    partial_sort(ranked.begin(), ranked.begin() + n, ranked.end(),
                 [](const Ranked &x, const Ranked &y) {
                   return x.score != y.score ? x.score > y.score
                                             : x.item < y.item;
                 });

    ranked.resize(n);
  }
  void summarize_history() {
    // Measure how unusual each candidate is for this buyer.
    for (int k = begin; k < end; k++) {
      auto &s = group.stats[group.history[k].item];
      popularity += log1pf(s.users);
      contacts += (s.messages + 1.f) / (s.users + 20);
      saved += (s.favorites + 1.f) / (s.users + 10);
      age += log1pf(s.first);
    }
    popularity /= end - begin;
    contacts /= end - begin;
    saved /= end - begin;
    age /= end - begin;
  }
  void connect_archived() {
    // Separate storage keeps archived links out of the retrieval score.
    if (auto it = group.archived.find(q.user); it != group.archived.end()) {
      for (auto &x : it->second) {
        archived_age = min(archived_age, x.age);
        archived_sent += x.sent;
        if (++archived_count <= 10)
          group.bridge(x, begin, extra);
      }
    }
  }
};

} // namespace retrieval
