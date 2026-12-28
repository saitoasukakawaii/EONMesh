// Local max-min smoothing on the auxiliary complex. Scores include all corners
// of the barycentric Hex8 subdivision. Wall, rim and port shape stay fixed.
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>
using namespace std;
using P = array<double, 3>;
using T = array<int, 4>;
using Tri = array<int, 3>;
P operator+(P a, P b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
P operator-(P a, P b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
P operator*(P a, double b) { return {a[0] * b, a[1] * b, a[2] * b}; }
double dot(P a, P b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
double sq(P a) { return dot(a, a); }
P cross(P a, P b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
double score(P a, P b, P c, P d) {
  double det = dot(b - a, cross(c - a, d - a));
  if (det <= 0)
    return -1;
  P x[4] = {a, b, c, d};
  P mid = (a + b + c + d) * .25;
  double worst = 0;
  for (int i = 0; i < 4; i++) {
    P u = x[(i + 1) % 4], v = x[(i + 2) % 4], w = x[(i + 3) % 4];
    worst = max(worst, sq(x[i] - u) * sq(x[i] - v) * sq(x[i] - w));
    worst = max(worst, 16 * sq(u - mid) * sq(v - mid) * sq(w - mid));
    P m = (u + v + w) * (1. / 3);
    // The two medians in the face span 3/4 the reference area.
    double r = sq(u - (v + w) * .5), s = sq(v - (u + w) * .5),
           t = sq(w - (u + v) * .5);
    worst = max(worst, (16. / 9) * max({r * s, s * t, r * t}) * sq(m - x[i]));
    for (int j = i + 1; j < 4; j++) {
      P e = (x[i] + x[j]) * .5;
      double prod = sq(x[i] - x[j]);
      for (int k = 0; k < 4; k++)
        if (k != i && k != j)
          prod *= sq(x[k] - e);
      worst = max(worst, prod);
    }
  }
  return det / sqrt(worst);
}

struct Optimize {
  vector<P> x, wall, initial;
  vector<T> tet;
  vector<Tri> tr;
  vector<int> fixed;
  vector<vector<int>> stars, side;
  double value(int i) {
    T t = tet[i];
    return score(x[t[0]], x[t[1]], x[t[2]], x[t[3]]);
  }
  double layer(int i) {
    Tri t = tr[i];
    double ret = 1;
    for (int j = 0; j < 3; j++) {
      int a = t[j], b = t[(j + 1) % 3], c = t[(j + 2) % 3];
      P w = wall[a] - x[a];
      for (auto ar : {&x, &wall}) {
        auto &p = *ar;
        P u = p[b] - p[a], v = p[c] - p[a];
        ret = min(ret, dot(cross(u, v), w) /
                           sqrt(max(1e-40, sq(u) * sq(v) * sq(w))));
      }
    }
    return ret;
  }
  double quality(int v, double stop) {
    double s = 1;
    for (int j : side[v]) {
      s = min(s, layer(j));
      if (s < stop)
        return s;
    }
    for (int j : stars[v]) {
      s = min(s, value(j));
      if (s < stop)
        return s;
    }
    return s;
  }
  // Measure the offset in the original incident planes. If the initial
  // curvature cap already gives less than the design, forbid further loss.
  bool preservesOffset(int v, P q, double floor) const {
    for (int j : side[v]) {
      const Tri &t = tr[j];
      P n = cross(wall[t[1]] - wall[t[0]], wall[t[2]] - wall[t[0]]);
      double required = min(floor * sqrt(sq(n)), dot(wall[v] - initial[v], n));
      if (dot(wall[v] - q, n) < required)
        return false;
    }
    return true;
  }
  void run(double minOffset) {
    initial = x;
    stars.resize(x.size());
    side.resize(x.size());
    for (int j = 0; j < (int)tet.size(); j++)
      for (int i : tet[j])
        stars.at(i).push_back(j);
    for (int j = 0; j < (int)tr.size(); j++)
      for (int i : tr[j])
        side.at(i).push_back(j);
    const P directions[] = {{1, 0, 0},           {0, 1, 0},
                            {0, 0, 1},           {.577, .577, .577},
                            {.577, -.577, .577}, {-.577, .577, .577},
                            {.577, .577, -.577}};
    vector<pair<double, int>> todo;
    for (int sweep = 0; sweep < 24; sweep++) {
      vector<double> bad(x.size(), 1.);
      double threshold = sweep < 3    ? .15
                         : sweep < 7  ? .20
                         : sweep < 14 ? .24
                                      : .26;
      for (int j = 0; j < (int)tet.size(); j++) {
        double q = value(j);
        if (q < threshold)
          for (int u : tet[j])
            bad[u] = min(q, bad[u]);
      }
      for (int j = 0; j < (int)tr.size(); j++) {
        double q = layer(j);
        if (q < threshold)
          for (int u : tr[j])
            bad[u] = min(q, bad[u]);
      }
      todo.clear();
      for (int i = 0; i < (int)x.size(); i++)
        if (!fixed[i] && bad[i] < threshold)
          todo.emplace_back(bad[i], i);
      sort(todo.begin(), todo.end());
      if (todo.empty())
        continue;
      for (auto item : todo) {
        int v = item.second;
        double best = quality(v, -1);
        if (best >= threshold)
          continue;
        double scale = 1.e10;
        for (int k : stars[v])
          for (int u : tet[k])
            if (u != v)
              scale = min(scale, sq(x[v] - x[u]));
        scale = sqrt(scale);
        bool on = v < (int)wall.size();
        double bound = on ? .42 * sqrt(sq(initial[v] - wall[v])) : 1.e10;
        P center = x[v], target = center;
        double r = min(scale * .28, bound * .75);
        for (int k = 0; k < 4; k++, r *= .44) {
          for (P d : directions)
            for (double sign : {1., -1.}) {
              P q = center + d * (sign * r);
              if (on && (sq(q - initial[v]) > bound * bound ||
                         sq(wall[v] - q) > 1.000001 * sq(wall[v] - initial[v]) ||
                         (minOffset > 0 && !preservesOffset(v, q, minOffset))))
                continue;
              x[v] = q;
              double s = quality(v, best);
              if (s > best + 1.e-8) {
                target = q;
                best = s;
              }
            }
          center = target;
          if (best >= threshold)
            break;
        }
        x[v] = target;
      }
    }
  }
};
template <class V> void fetch(ifstream &s, V &v, int n) {
  v.resize(n);
  s.read(reinterpret_cast<char *>(v.data()), n * sizeof(v[0]));
}
int main() try {
  ifstream f("opt.bin", ios::binary);
  f.exceptions(ios::failbit | ios::badbit);
  T h;
  f.read(reinterpret_cast<char *>(&h), sizeof(h));
  Optimize a;
  fetch(f, a.x, h[0]);
  fetch(f, a.tet, h[1]);
  fetch(f, a.wall, h[2]);
  fetch(f, a.tr, h[3]);
  fetch(f, a.fixed, h[0]);
  double minOffset;
  f.read(reinterpret_cast<char *>(&minOffset), sizeof(minOffset));
  a.run(minOffset);
  ofstream g("move.bin", ios::binary);
  g.exceptions(ios::failbit | ios::badbit);
  g.write(reinterpret_cast<char *>(a.x.data()), sizeof(P) * a.x.size());
  return 0;
} catch (const exception &e) {
  cerr << e.what() << endl;
  return 1;
}
