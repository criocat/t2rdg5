#pragma once
#include "candidates.hpp"
#include <ostream>
namespace retrieval {
using namespace std;
// Keep the column order in types.hpp independent of how features are grouped.
struct FeatureWriter {
  const Candidates &request;

  static void demand(Features &f, const Stats &s) {
    f.users = s.users;
    f.views = s.views;
    f.favorites = s.favorites;
    f.messages = s.messages;
    f.first = s.first;
    f.last = s.last;
    f.hour = s.hour;
    f.six = s.six;
    f.day = s.day;
    f.week = s.week;
    f.msg_day = s.msg_day;
    f.fav_day = s.fav_day;
    f.msg_ratio = s.messages / (s.users + 5.f);
    f.fav_ratio = s.favorites / (s.users + 5.f);
    f.six_ratio = (s.six + 0.1f) / (s.week + 1);
    f.day_ratio = (s.day + 0.1f) / (s.users + 1);
    f.lifespan = s.first - s.last;
    f.views_per_user = s.views / (1.f + s.users);
    f.msg_last = s.msg_last;
    f.msg_six = s.msg_six;
    f.msg_week = s.msg_week;
    f.saved_week = s.saved_week;
    f.repeat = s.repeat;
    f.buyer_depth = s.depth / (s.users + 1);
    f.buyer_rate = s.rate / (s.users + 1);
    f.contact_lift = (s.messages + 1.f) / (s.rate + 1.f);
    f.weighted_contacts = s.weighted;
    f.unique_interest = s.attention / (s.users + 1);
    f.engaged = (s.engaged + 1.f) / (s.users + 5);
    f.exit_rate = (s.exits + 1.f) / (s.users + 5);
    f.audience_dwell = (s.dwell + 30.f) / (s.users + 3);
    f.fresh_visitors = (s.fresh + 0.1f) / (s.day + 1);
    f.selective_contacts = s.selective;
    f.selective_saves = s.saves;
    f.buyer_recency = s.recency / (s.users + 1);
    f.recent_dwell = (s.recent_dwell + 30.f) / (s.day + 3);
    f.recent_exit = (s.recent_exit + 1.f) / (s.day + 5);
    f.recent_engaged = (s.recent_engaged + 1.f) / (s.day + 5);
    f.recent_selective = s.recent_selective;
  }
  static void similarity(Features &f, const Stats &s, const Candidate &c) {
    f.hits = c.hits;
    f.anchor_hits = c.anchor_hits;
    f.co_msg = c.co_msg;
    f.co_fav = c.co_fav;
    f.near = c.near;
    f.after = c.after;
    f.weight = c.weight;
    f.anchor_weight = c.anchor_weight;
    f.best = c.best;
    f.similarity = c.similarity;
    f.intent = c.intent;
    f.recent = c.recent;
    f.forward = c.forward;
    f.close = c.close;
    f.pair_msg = c.pair_msg;
    f.pair_fav = c.pair_fav;
    f.strongest = c.strongest;
    f.knn = c.knn;
    f.knn_msg = c.knn_msg;
    f.knn_fav = c.knn_fav;
    f.knn_best = c.knn_best;
    f.knn_next = c.knn_next;
    f.overlap = c.overlap;
    f.supporters = c.supporters;
    f.intent_norm = c.intent / (1 + s.users);
    f.hit_ratio = c.hits / (s.users + 1.f);
    f.co_conversion = c.co_msg / (1.f + c.hits);
    f.short_term = c.recent / (1.f + c.close);
  }
  void personal(Features &f, const Candidate &c, const Interaction &x) const {
    f.own_views = x.views;
    f.own_favorites = x.favorites;
    f.age = x.age;
    f.own_first = x.first;
    f.fav_age = x.fav_age;
    f.position = c.position;
    f.gap = x.age - request.q.time;
    f.anchor_age = request.q.time;
    f.breadth = request.end - request.begin;
    f.sent = request.messages;
    f.saved = request.favorites;
    f.anchor_users = request.group.stats[request.a].users;
    f.anchor_trend = request.group.stats[request.a].trend;
    f.size = request.group.items.size();
    f.local_size = request.group.local.at(request.loc).size();
    f.dwell = x.dwell;
    f.max_dwell = x.max_dwell;
    f.visits = x.visits;
    f.anchor_messages = request.anchor.messages;
    f.anchor_favorites = request.anchor.favorites;
    f.anchor_views = request.anchor.views;
    f.last_msg = request.last_msg;
    f.last_fav = request.last_fav;
    f.recent_count = request.recent;
    f.own_span = x.first - x.age;
    f.msg_gap = x.age - request.last_msg;
  }
  void context(Features &f, const Stats &s, const Candidate &c, int rank,
               int &unseen) const {
    f.new_rank = c.self < 0 ? unseen++ : -1;
    f.score_share = c.score / (request.ranked.front().score + 1e-6f);
    f.new_score_ratio = c.score / (request.max_unseen + 1e-6f);
    f.top_gap = rank ? c.score / (request.ranked[rank - 1].score + 1e-6f) : 1;
    f.weight_share = c.weight / (request.peak_values.weight + 1e-6f);
    f.anchor_share =
        c.anchor_weight / (request.peak_values.anchor_weight + 1e-6f);
    f.knn_share = c.knn / (request.peak_values.knn + 1e-6f);
    f.support_share = c.supporters / (request.peak_values.supporters + 1.f);
    f.contact_share = c.knn_msg / (request.peak_values.knn_msg + 1e-6f);
    f.intent_share = c.intent / (request.peak_values.intent + 1e-6f);
    f.hit_share = c.hits / (request.peak_values.hits + 1.f);
    f.mean_pop = request.popularity;
    f.relative_pop = log1pf(s.users) - request.popularity;
    f.mean_fav = request.saved;
    f.relative_fav = (s.favorites + 1.f) / (s.users + 10) / request.saved;
    f.mean_contact = request.contacts;
    f.relative_contact = (s.messages + 1.f) / (s.users + 20) / request.contacts;
    f.relative_age = log1pf(s.first) - request.age;
    f.trend_share = s.trend / request.max_trend;
  }
  void archived_links(Features &f, const Stats &s, const Candidate &c,
                      const Bridge &b) const {
    float h = b.bridge_hits, w = b.bridge_weight;
    f.archived_count = float(request.archived_count);
    f.archived_age = float(request.archived_age);
    f.archived_sent = float(request.archived_sent);
    f.bridge_hits = h;
    f.bridge_contacts = float(b.bridge_contacts);
    f.bridge_weight = w;
    f.bridge_best = b.bridge_best;
    f.bridge_ratio = h / (1 + s.users);
    f.bridge_after = float(b.bridge_after);
    f.bridge_near = float(b.bridge_near);
    f.bridge_saved = float(b.bridge_saved);
    f.bridge_intent = b.bridge_intent;
    f.bridge_norm = w / sqrtf(s.users + 1);
    f.bridge_relative = w / (.0001f + c.weight);
    f.bridge_contact_share = b.bridge_contacts / (h + 1);
    f.bridge_near_share = b.bridge_near / (h + 1);
    f.bridge_after_share = b.bridge_after / (h + 1);
    f.bridge_saved_share = b.bridge_saved / (h + 1);
    f.combined_norm = (c.weight + w) / sqrtf(s.users + 1);
    f.bridge_hit_ratio = h / (1 + c.hits);
  }
  void write(const vector<int> &targets, ostream &out) const {
    int unseen = 0;
    // Keep even requests with zero retrieved positives for the denominator.
    for (int rank = 0; rank < int(request.ranked.size()); rank++) {
      int i = request.ranked[rank].item;
      auto &s = request.group.stats[i];
      auto &c = request.pool.at(i);
      Interaction x = c.self < 0 ? Interaction{i, 30 * DAY, 30 * DAY}
                                 : request.group.history[c.self];
      int loc_count = request.locations.at(request.group.items[i].location);
      Row row{request.q.user, request.group.items[request.a].id,
              request.group.items[i].id, int(targets.size()),
              int(find(targets.begin(), targets.end(), i) != targets.end())};
      auto &f = row.features;
      f.rank = rank;
      f.score = c.score;
      f.trend = s.trend;
      f.rel_trend = s.trend / request.peak;
      f.same_location = request.group.items[i].location == request.loc;
      f.location_count = loc_count;
      f.location_share = float(loc_count) / max(1, request.end - request.begin);

      demand(f, s);
      similarity(f, s, c);
      personal(f, c, x);
      context(f, s, c, rank, unseen);
      auto it = request.extra.find(i);
      archived_links(f, s, c,
                     it == request.extra.end() ? Bridge{} : it->second);
      out.write(reinterpret_cast<char *>(&row), sizeof(row));
    }
  }
};

inline void recommend(const Pool &group, const Task &task, ostream &out,
                      int limit) {
  Candidates candidates(group, task);
  candidates.collect();
  candidates.select(limit);
  candidates.summarize_history();
  candidates.connect_archived();
  FeatureWriter{candidates}.write(task.targets, out);
}

} // namespace retrieval
