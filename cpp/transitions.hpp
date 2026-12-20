#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>
namespace transitions {
using namespace std;
// The rows below match the int32 arrays passed by sequence.py.
struct Event {
  int user, item, t, kind;
};
struct Row {
  int user, anchor, item;
};
static_assert(sizeof(Event) == 16 && sizeof(Row) == 12);

// Visit the anchor first, then up to 17 distinct recent items. Each query
// owns a disjoint output slice, so scheduling cannot change the sum order.
template <class Callback>
void visit_seeds(const Event *ev, int n, const int *idx, const Row *row, int nr,
                 int cutoff, int threads, Callback accumulate) {
  vector<int> starts;
  for (int i = 0; i < nr; i++)
    if (i == 0 || row[i].user != row[i - 1].user ||
        row[i].anchor != row[i - 1].anchor)
      starts.push_back(i);
  starts.push_back(nr);
#pragma omp parallel for schedule(dynamic, 8) num_threads(threads)
  for (int g = 0; g < int(starts.size()) - 1; g++) {
    int begin = starts[g], end = starts[g + 1], u = row[begin].user,
        a = row[begin].anchor;
    unordered_map<int, int> target;
    target.reserve(2 * (end - begin));
    for (int i = begin; i < end; i++)
      target[row[i].item] = i;
    int stop = lower_bound(
                   ev, ev + n, make_pair(u, cutoff),
                   [](auto &e, auto p) { return make_pair(e.user, e.t) < p; }) -
               ev;
    unordered_set<int> seen;
    // Scan the full index but count only events before cutoff, excluding this
    // buyer.
    auto seed = [&](int item, int rank, float strength) {
      auto l = lower_bound(idx, idx + n, item,
                           [&](int k, int id) { return ev[k].item < id; });
      auto r = upper_bound(l, idx + n, item,
                           [&](int id, int k) { return id < ev[k].item; });
      accumulate(u, a, target, item, rank, strength, l, r);
    };
    seen.insert(a);
    seed(a, 0, 1);
    for (int k = stop - 1; k >= 0 && ev[k].user == u && seen.size() < 18; k--) {
      auto &e = ev[k];
      if (cutoff - e.t > 604800)
        break;
      if (seen.insert(e.item).second)
        seed(e.item, seen.size() - 1,
             (1 + e.kind * .7f) /
                 (1 + .16f * (seen.size() - 1) + (cutoff - e.t) / 86400.f));
    }
  }
}
} // namespace transitions
