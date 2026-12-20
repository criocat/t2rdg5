#pragma once
#include "types.hpp"
#include <algorithm>
#include <cmath>
namespace retrieval {
using namespace std;
struct Stats {
  int users = 0, views = 0, favorites = 0, messages = 0, last = 30 * DAY,
      first = 0;
  int hour = 0, six = 0, day = 0, week = 0, msg_day = 0, fav_day = 0;
  float trend = 0;
  int msg_last = 30 * DAY, msg_six = 0, msg_week = 0, saved_week = 0,
      repeat = 0;
  float depth = 0, rate = 0, weighted = 0, attention = 0, dwell = 0;
  float selective = 0, saves = 0, recency = 0, recent_dwell = 0,
        recent_selective = 0;
  int engaged = 0, exits = 0, fresh = 0, recent_exit = 0, recent_engaged = 0;
  vector<Edge> buyers;
  // The buyer's contact rate on other items estimates their propensity
  // to write. A message from a selective buyer carries more weight.
  void audience(const Interaction &x, int count, int sent, int saved, int age) {
    depth += log1pf(count);
    rate += (sent - x.messages + 0.5f) / (count + 4.f);
    weighted += x.messages / sqrtf(count);
    attention += 1.f / count;
    float seconds = clamp(x.max_dwell, 0, 180);
    dwell += seconds;
    bool interested = seconds >= 30 || x.visits > 1 || x.favorites;
    engaged += interested;
    exits += x.dwell < 0;
    fresh += x.first < DAY;
    selective += x.messages / (sent + 0.5f);
    saves += x.favorites / (saved + 0.5f);
    recency += 1.f / (1 + age / 86400.f);
    if (x.age < DAY) {
      recent_dwell += seconds;
      recent_exit += x.dwell < 0;
      recent_engaged += interested;
      recent_selective += x.messages / (sent + 0.5f);
    }
  }
  void add(const Interaction &x, Edge e) {
    users++;
    views += x.views;
    favorites += x.favorites;
    messages += x.messages;
    last = min(last, x.age);
    first = max(first, x.first);
    hour += x.age < 3600;
    six += x.age < 21600;
    day += x.age < DAY;
    week += x.age < 7 * DAY;
    msg_day += x.msg_age < DAY;
    msg_six += x.msg_age < 21600;
    msg_week += x.msg_age < 7 * DAY;
    saved_week += x.fav_age < 7 * DAY;
    msg_last = min(msg_last, x.msg_age);
    repeat += x.visits > 1;
    fav_day += x.fav_age < DAY;
    buyers.push_back(e);
  }
  void finish() {
    trend = (0.2f * users + week + 4 * day + 6 * six + 8 * hour +
             3 * favorites + 10 * messages + 10 * fav_day + 30 * msg_day + 1) /
            powf(1 + last / 86400.f, 0.65f);
  }
};

} // namespace retrieval
