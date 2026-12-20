// Build features for previously visited candidates across the full catalog.
// Events are sorted by buyer, time, item and event kind, all ascending.
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

struct Event {
  int32_t user, item, time, kind;
};
struct Query {
  int32_t user, item, anchor, dwell, max_dwell;
};
struct Activity {
  int last = -1, peak = -1, seconds = 0, views = 0, position = 0, age = -1,
      following = -1, last_view = -1;
};
static_assert(sizeof(Event) == 16 && sizeof(Query) == 20);

struct Session {
  std::unordered_map<int, Activity> &items;
  int actions = 0, seconds = 0, contacts = 0, contact = -1, last = -1;
  void collect(const Event *events, int64_t n, int user, int cutoff) {
    auto stop = events + n;
    auto it = std::lower_bound(
        events, stop, user, [](const Event &x, int u) { return x.user < u; });
    for (; it < stop && it->user == user && it->time < cutoff; ++it) {
      int gap = -1, kind = -1;
      // Never use a future event to close the final observed interval.
      if (it + 1 < stop && it[1].user == user && it[1].time < cutoff) {
        gap = it[1].time - it->time;
        kind = it[1].kind + 3 * (it[1].item == it->item);
      }
      auto &s = items[it->item];
      s.last = gap;
      s.following = kind;
      s.position = ++actions;
      s.age = last = cutoff - it->time;
      if (it->kind == 0) {
        s.last_view = gap;
        s.views++;
        s.peak = std::max(s.peak, gap);
        s.seconds += std::clamp(gap, 0, 180);
        seconds += std::clamp(gap, 0, 180);
      }
      if (it->kind == 2) {
        contacts++;
        contact = s.age;
      }
    }
  }
  void write_activity(float *v, const Query &q, const Activity &s,
                      const Activity &anchor) const {
    // Column order matches SESSION in session.py.

    v[0] = s.last;
    v[1] = s.last_view;
    v[2] = s.peak;
    v[3] = s.seconds;
    v[4] = s.following;
    v[5] = actions - s.position;
    v[6] = s.age - last;
    v[7] = s.age - contact;
    v[8] = anchor.position - s.position;
    v[9] = s.seconds / (1.f + s.views);
    v[10] = s.seconds / (10.f + seconds);
    v[11] = s.seconds * (1.f + actions) / ((1.f + s.views) * (30.f + seconds));
    v[12] = s.last - q.dwell;
    v[13] = s.peak - q.max_dwell;
    v[14] = s.seconds / (10.f + anchor.seconds);
    v[15] = contacts;
  }
};

extern "C" void compute(const Event *events, int64_t n, const Query *rows,
                        int count, int cutoff, float *out) {
  // Process all queries of a buyer together, keeping only one history in RAM.
  std::vector<int> order(count);
  for (int i = 0; i < count; i++)
    order[i] = i;
  std::sort(order.begin(), order.end(),
            [&](int a, int b) { return rows[a].user < rows[b].user; });
  std::unordered_map<int, Activity> items;
  for (int begin = 0, end; begin < count; begin = end) {
    int user = rows[order[begin]].user;
    items.clear();
    Session session{items};
    session.collect(events, n, user, cutoff);
    for (end = begin; end < count && rows[order[end]].user == user; end++) {
      int idx = order[end];
      const auto &q = rows[idx];
      const auto &s = items[q.item];
      const auto &anchor = items[q.anchor];
      session.write_activity(out + idx * 16, q, s, anchor);
    }
  }
}
