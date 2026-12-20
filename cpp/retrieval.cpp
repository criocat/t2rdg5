// Build independent recommendation pools for each (microcategory, region).
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <span>
#include <syncstream>
#include <unordered_map>
#include <vector>

#include "features.hpp"
using namespace retrieval;

// Targets are collected separately and only used for labels after selection.
Task buyer_history(Pool &p, span<Event> events,
                   const unordered_map<int, int> &index, int cutoff) {
  int user = events.front().user;
  int begin = p.history.size();
  unordered_map<int, int> seen;
  Query q{p.items[0].group, user, -1, 0};
  vector<int> targets;
  for (size_t j = 0; j < events.size(); j++) {
    auto e = events[j];
    int age = cutoff - e.time;
    if (age <= -DAY)
      continue;
    int i = index.at(e.item);
    if (age <= 0) {
      if (e.kind == 2 &&
          (seen.count(i) == 0 || !p.history[seen.at(i)].messages))
        targets.push_back(i);
      continue;
    }
    if (e.kind == 0 && age <= 21600) {
      q.anchor = i;
      q.time = age;
    }
    auto [it, inserted] = seen.emplace(i, p.history.size());
    if (inserted)
      p.history.push_back({i, age, age});
    auto &x = p.history[it->second];
    if (inserted || x.age - age > 1800)
      x.visits++;
    x.age = age;
    // Time until the next event in this user-group, censored at cutoff.
    x.dwell = j + 1 < events.size() && events[j + 1].time < cutoff
                  ? events[j + 1].time - e.time
                  : -1;
    x.max_dwell = max(x.max_dwell, x.dwell);
    if (e.kind == 0)
      x.views++;
    if (e.kind == 1) {
      x.favorites++;
      x.fav_age = age;
    }
    if (e.kind == 2) {
      x.messages++;
      x.msg_age = age;
    }
  }
  int end = p.history.size();

  return {q, begin, end, move(targets)};
}
void update_statistics(Pool &p, int begin, int end) {
  int sent = 0, saved = 0;
  for (int j = begin; j < end; j++) {
    sent += p.history[j].messages;
    saved += p.history[j].favorites;
  }
  sort(p.history.begin() + begin, p.history.end(), [](auto &x, auto &y) {
    return x.age != y.age ? x.age < y.age : x.item < y.item;
  });
  for (int j = begin; j < end; j++) {
    auto &x = p.history[j];
    p.stats[x.item].audience(x, end - begin, sent, saved, p.history[begin].age);
    p.stats[x.item].add(x, {j, begin, end});
  }
}
void snapshot(span<Item> items, span<Event> events, span<Query> queries,
              span<Event> archived, int day) {
  if (day == 0 && queries.empty())
    return;
  int cutoff = -day * DAY;
  Pool p(items);
  unordered_map<int, int> index;
  for (int i = 0; i < int(items.size()); i++)
    index[items[i].id] = i;
  vector<Task> tasks;
  size_t next = 0, cursor = 0;
  for (size_t start = 0, stop; start < events.size(); start = stop) {
    int user = events[start].user;
    stop = start + 1;
    while (stop < events.size() && events[stop].user == user)
      stop++;

    auto [q, begin, end, targets] =
        buyer_history(p, events.subspan(start, stop - start), index, cutoff);
    update_statistics(p, begin, end);
    while (cursor < archived.size() && archived[cursor].user < user)
      ++cursor;
    auto first = cursor;
    while (cursor < archived.size() && archived[cursor].user == user)
      ++cursor;
    p.remember(user, begin, end, archived.subspan(first, cursor - first),
               cutoff);
    if (day) {
      erase(targets, q.anchor);
      sort(targets.begin(), targets.end());
      targets.erase(unique(targets.begin(), targets.end()), targets.end());
      if (q.anchor >= 0 && !targets.empty())
        tasks.push_back({q, begin, end, move(targets)});
    } else if (next < queries.size() && queries[next].user == user) {
      q = queries[next++];
      q.anchor = index.at(q.anchor);
      q.time = -q.time;
      tasks.push_back({q, begin, end, {}});
    }
  }
  if (!day && next != queries.size())
    throw runtime_error("Request without history");
  p.prepare();
  // Stream inference to avoid storing tens of GB of feature matrices.
  if (!day) {
    for (auto &t : tasks) {
      osyncstream batch(cout);
      recommend(p, t, batch, 500);
    }
    return;
  }
  ofstream out("artifacts/day" + to_string(day) + "/" +
                   to_string(items[0].group) + ".bin",
               ios::binary);
  out.exceptions(ios::badbit | ios::failbit);
  for (auto &t : tasks)
    recommend(p, t, out, day <= 9 ? 500 : 100);
}

template <class T> struct Table {
  vector<T> data;
  vector<span<T>> groups;
  Table(string name) {
    ifstream f("artifacts/" + name + ".bin", ios::binary | ios::ate);
    if (!f)
      throw runtime_error("Run prepare.py first");
    data.resize(f.tellg() / sizeof(T));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char *>(data.data()), data.size() * sizeof(T)))
      throw runtime_error(name);
    if (data.empty())
      return;
    groups.resize(data.back().group + 1);
    for (size_t i = 0, j; i < data.size(); i = j) {
      j = i + 1;
      while (j < data.size() && data[j].group == data[i].group)
        j++;
      groups[data[i].group] = span(data).subspan(i, j - i);
    }
  }
  span<T> operator[](int g) {
    return g < int(groups.size()) ? groups[g] : span<T>{};
  }
};

int main(int argc, char **argv) {
  ios::sync_with_stdio(false);
  Table<Item> items("items");
  Table<Event> archived("archived");
  Table<Event> events("events");
  bool stepik = argc == 2 && string(argv[1]) == "--stepik";
  Table<Query> requests(stepik ? "requests_stepik" : "requests");
  for (int k = 1; k < argc; k++) {
    int day = stepik ? 0 : stoi(argv[k]);
    filesystem::create_directories("artifacts/day" + to_string(day));
#pragma omp parallel for schedule(dynamic)
    for (int g = 1; g < int(items.groups.size()); g++)
      snapshot(items[g], events[g], requests[g], archived[g], day);
    cerr << "Finished day " << day << endl;
  }
}
