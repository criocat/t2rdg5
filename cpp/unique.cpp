#include "transitions.hpp"
using namespace transitions;
using namespace std;
constexpr int F = 18;
struct Link {
  float peak = 0, attention = 0, age = 1e9;
  bool msg = false, fav = false, forward = false;
};
extern "C" void compute(const Event *ev, int n, const int *idx, const Row *row,
                        int nr, int cutoff, float *out) {
  visit_seeds(
      ev, n, idx, row, nr, cutoff, 6,
      [&](int u, int a, const unordered_map<int, int> &target, int item,
          int rank, float strength, const int *l, const int *r) {
        unordered_map<int, Link> all;
        int count = 0;
        int last = -1;
        for (auto j = l; j < r; j++) {
          auto &e = ev[*j];
          if (e.t >= cutoff || e.user == u || cutoff - e.t > 7 * 86400)
            continue;
          if (last == -1 || ev[last].user != e.user)
            count++;
          last = *j;
        }
        if (!count)
          return;
        float w = strength / sqrtf(count + 5);
        // The stable item index keeps one buyer contiguous within a seed.
        for (auto j = l; j < r;) {
          const int user = ev[*j].user;
          // Aggregate repeated events into one link per buyer, seed and
          // candidate.
          all.clear();
          for (; j < r && ev[*j].user == user; ++j) {
            int k = *j;
            const auto &s = ev[k];
            if (s.t >= cutoff || s.user == u || cutoff - s.t > 7 * 86400)
              continue;
            for (int dir : {-1, 1}) {
              int dist = 0, prev = item;
              for (int m = k + dir; m >= 0 && m < n && dist < 12; m += dir) {
                const auto &z = ev[m];
                if (z.user != s.user || z.t >= cutoff)
                  break;
                int dt = abs(z.t - s.t);
                if (dt > 1800)
                  break;
                if (z.item != prev)
                  ++dist;
                prev = z.item;
                if (z.item == item)
                  continue;
                auto match = target.find(z.item);
                if (match == target.end())
                  continue;
                auto &p = all[match->second];
                p.peak = max(p.peak, 1.f / (1 + .3f * dist + dt / 200.f));
                p.msg |= z.kind == 2;
                p.fav |= z.kind == 1;
                p.forward |= dir > 0;
                p.age = min(p.age, float(cutoff - z.t));
                if (z.kind == 0 && m + 1 < n && ev[m + 1].user == user &&
                    ev[m + 1].t < cutoff) {
                  float gap = ev[m + 1].t - z.t;
                  if (gap < 600)
                    p.attention = max(p.attention, min(1.f, gap / 40.f));
                }
              }
            }
          }
          for (auto &[id, p] : all) {
            float *v = out + F * id;
            float b = w * p.peak, day = 1 / (1 + p.age / 86400),
                  hr = 1 / (1 + p.age / 3600);
            v[0] += b;
            v[1] += b * day;
            v[2] += b * hr;
            v[3] += b * (p.age < 21600);
            v[4] += b * (p.age < 86400);
            v[5] += b * day * p.msg;
            v[6] += b * day * p.fav;
            v[7] += b * day * p.attention;
            v[8] += b * day * p.forward;
            v[9] += b * day * (rank < 4);
            v[10] = max(v[10], day);
            v[11] += 1;
            v[12] += day;
            v[13] += hr;
            v[14] += p.msg;
            v[15] += p.fav;
            if (item == a) {
              v[16] += b * day;
              v[17] += hr;
            }
          }
        }
      });
}
