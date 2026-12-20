#include "transitions.hpp"
using namespace transitions;
using namespace std;
constexpr int F = 22;
extern "C" void compute(const Event *ev, int n, const int *idx, const Row *row,
                        int nr, int cutoff, float *out) {
  visit_seeds(ev, n, idx, row, nr, cutoff, 7,
              [&](int u, int a, const unordered_map<int, int> &target, int item,
                  int rank, float strength, const int *l, const int *r) {
                int count = 0;
                for (auto j = l; j < r; j++)
                  count += ev[*j].t < cutoff && ev[*j].user != u;
                if (!count)
                  return;
                float w = strength / sqrtf(count + 5);
                for (auto j = l; j < r; j++) {
                  int k = *j;
                  const auto &s = ev[k];
                  if (s.t >= cutoff || s.user == u)
                    continue;
                  for (int dir : {-1, 1}) {
                    // Count changes of item, including returns to previously
                    // visited items.
                    int dist = 0, prev = item;
                    for (int m = k + dir; m >= 0 && m < n && dist < 6;
                         m += dir) {
                      const auto &z = ev[m];
                      if (z.user != s.user || z.t >= cutoff)
                        break;
                      int dt = abs(z.t - s.t);
                      if (dt > 3600)
                        break;
                      if (z.item != prev)
                        ++dist;
                      prev = z.item;
                      if (z.item == item)
                        continue;
                      auto match = target.find(z.item);
                      if (match == target.end())
                        continue;
                      float *p = out + F * match->second;
                      float v = w / (.5f + dist) / (1 + dt / 180.f);
                      bool direct = dist == 1;
                      float rec = 1 / (1 + (cutoff - z.t) / 86400.f);
                      // Columns follow RAW in sequence.py.
                      p[0] += v;
                      p[1] += v * (dir > 0);
                      p[2] += v * direct;
                      p[3] += v * direct * (dir > 0);
                      p[4] += v * (z.kind == 2);
                      p[5] += v * (z.kind == 1);
                      p[6] += v * (s.kind == 2 && z.kind == 2);
                      p[7] += v * rec;
                      p[8] += v * rec * (dir > 0);
                      p[9] += v * (dt < 60);
                      p[10] = max(p[10], v);
                      p[11] += v * (rank < 4);
                      if (item == a) {
                        p[12] += v;
                        p[13] += v * (dir > 0);
                        p[14] += direct;
                        p[15] += direct * (dir > 0);
                        p[16] += z.kind == 2;
                        p[17] += v * rec;
                      }
                      if (dir == 1 && z.kind == 0 && m + 1 < n &&
                          ev[m + 1].user == z.user && ev[m + 1].t < cutoff) {
                        p[18] += v * (ev[m + 1].t - z.t >= 20);
                        p[19] += v * (ev[m + 1].item == item);
                      }
                      p[20] += v * (z.kind == 2 && dir > 0);
                      p[21] += v * (s.kind > 0);
                    }
                  }
                }
              });
}
