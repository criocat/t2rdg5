#pragma once
#include <vector>
namespace retrieval {
using namespace std;
constexpr int DAY = 86400;
struct Item {
  int group, id, location;
};
struct Query {
  int group, user, anchor, time;
};
struct Event {
  int group, user, item, time, kind;
};

// Times below are ages in seconds at the snapshot, smaller means newer.
struct Interaction {
  int item, age, first, views = 0, favorites = 0, messages = 0,
                        fav_age = 30 * DAY, msg_age = 30 * DAY, dwell = -1,
                        max_dwell = -1, visits = 0;
};
struct Edge {
  int index, begin, end;
};
struct Bridge {
  int bridge_hits = 0, bridge_contacts = 0, bridge_saved = 0, bridge_near = 0,
      bridge_after = 0;
  float bridge_weight = 0, bridge_best = 0, bridge_intent = 0;
};
struct Candidate {
  float knn = 0, knn_msg = 0, knn_fav = 0, knn_best = 0, knn_next = 0;
  int overlap = 0, supporters = 0;
  int self = -1, position = 0, hits = 0, anchor_hits = 0, co_msg = 0,
      co_fav = 0, near = 0, after = 0;
  float intent = 0, recent = 0, forward = 0, close = 0, pair_msg = 0,
        pair_fav = 0, strongest = 0, weight = 0, anchor_weight = 0, best = 0,
        similarity = 0, score = 0;
};
// Binary layout shared with schema.py. Keep features in this order.
struct Features {
  float rank, score, trend, rel_trend, same_location, location_count,
      location_share;
  float users, views, favorites, messages, first, last, hour;
  float six, day, week, msg_day, fav_day, msg_ratio, fav_ratio;
  float six_ratio, day_ratio, hits, anchor_hits, co_msg, co_fav, near;
  float after, weight, anchor_weight, best, similarity, own_views,
      own_favorites;
  float age, own_first, fav_age, position, gap, anchor_age, breadth;
  float sent, saved, anchor_users, anchor_trend, size, local_size, lifespan;
  float views_per_user, msg_last, msg_six, msg_week, saved_week, repeat, dwell;
  float max_dwell, visits, intent, recent, forward, close, pair_msg;
  float pair_fav, strongest, anchor_messages, anchor_favorites, anchor_views,
      last_msg, last_fav;
  float recent_count, own_span, msg_gap, knn, knn_msg, knn_fav, knn_best;
  float knn_next, overlap, supporters, intent_norm, hit_ratio, co_conversion,
      short_term;
  float buyer_depth, buyer_rate, contact_lift, weighted_contacts,
      unique_interest, engaged, exit_rate, audience_dwell, fresh_visitors,
      selective_contacts, selective_saves, buyer_recency, recent_dwell,
      recent_exit, recent_engaged, recent_selective;
  float new_rank, score_share, weight_share, anchor_share, knn_share,
      support_share, contact_share, intent_share, hit_share, mean_pop,
      relative_pop, mean_fav, relative_fav, mean_contact, relative_contact,
      relative_age, trend_share, top_gap, new_score_ratio;
  float archived_count, archived_age, archived_sent, bridge_hits,
      bridge_contacts, bridge_weight, bridge_best, bridge_ratio, bridge_after,
      bridge_near, bridge_saved, bridge_intent, bridge_norm, bridge_relative,
      bridge_contact_share, bridge_near_share, bridge_after_share,
      bridge_saved_share, combined_norm, bridge_hit_ratio;
};
struct Row {
  int user, anchor, item, total, label;
  Features features;
};
static_assert(sizeof(Row) == 144 * 4);
struct Task {
  Query q;
  int begin, end;
  vector<int> targets;
};

} // namespace retrieval
