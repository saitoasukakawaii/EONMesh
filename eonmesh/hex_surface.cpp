// Isotropic coarsening of an oriented, closed triangular PLC. All positions in
// mm. Private binary stream shared with centerline_hex.py. No solver
// connectivity here.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace std;
using P = array<double, 3>;
using T = array<int32_t, 3>;
P operator+(P a, P b) {
  for (int j = 0; j < 3; j++)
    a[j] += b[j];
  return a;
}
P operator-(P a, P b) {
  for (int j = 0; j < 3; j++)
    a[j] -= b[j];
  return a;
}
P operator*(P a, double b) {
  for (double &v : a)
    v *= b;
  return a;
}
double dot(P a, P b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
double sq(P a) { return dot(a, a); }
P cross(P a, P b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
bool has(T t, int j) { return t[0] == j || t[1] == j || t[2] == j; }
struct Edge {
  double len;
  int a, b;
};
struct Surface {
  vector<P> p;
  vector<double> h;
  vector<T> f;
  vector<P> ref;
  vector<int32_t> patch, rim;
  vector<vector<int>> adj;
  void remove(int v, int i) {
    auto &r = adj[v];
    auto it = find(r.begin(), r.end(), i);
    if (it == r.end())
      throw runtime_error("bad incidence");
    *it = r.back();
    r.pop_back();
  }
  void replace(int i, T t) {
    for (int u : f[i])
      remove(u, i);
    f[i] = t;
    if (t[0] >= 0)
      for (int u : t)
        adj[u].push_back(i);
  }
  P normal(T t) { return cross(p[t[1]] - p[t[0]], p[t[2]] - p[t[0]]); }
  double score(T t) {
    double d =
        sq(p[t[1]] - p[t[0]]) + sq(p[t[2]] - p[t[1]]) + sq(p[t[0]] - p[t[2]]);
    return sq(normal(t)) / max(1.e-30, d * d);
  }
  bool joined(int a, int b) {
    for (int i : adj[a])
      if (has(f[i], b))
        return true;
    return false;
  }
  bool collapse(int a, int b) {
    if (adj[a].empty() || adj[b].empty())
      return false;
    if (rim[b])
      swap(a, b);
    if (rim[b] && rim[a] != rim[b])
      return false;
    vector<int> both, around;
    for (int i : adj[a]) {
      if (has(f[i], b))
        both.push_back(i);
      else
        around.push_back(i);
    }
    if (both.size() != 2)
      return false;
    if (rim[b] && patch[both[0]] == patch[both[1]])
      return false;
    for (int i : adj[b])
      if (!has(f[i], a)) {
        around.push_back(i);
        for (int u : f[i])
          if (u != b && !has(f[both[0]], u) && !has(f[both[1]], u) &&
              joined(a, u))
            return false;
      }
    P mid = (rim[a] && !rim[b]) ? p[a] : (p[a] + p[b]) * .5;
    for (int i : around) {
      T t = f[i];
      int v = has(t, a) ? a : b;
      P prev = normal(t), save = p[v];
      p[v] = mid;
      P next = normal(t);
      double q = score(t);
      p[v] = save;
      if (dot(ref[i], next) < .55 * sqrt(sq(ref[i]) * sq(next)) ||
          dot(prev, next) < .72 * sqrt(sq(prev) * sq(next)) || q < .002)
        return false;
    }
    for (int i : both)
      replace(i, {-1, -1, -1});
    while (!adj[b].empty()) {
      int i = adj[b].back();
      T t = f[i];
      for (int &u : t)
        if (u == b)
          u = a;
      replace(i, t);
    }
    p[a] = mid;
    if (!rim[a] || rim[b])
      h[a] = .5 * (h[a] + h[b]);
    return true;
  }
  void flip() {
    for (int i = 0; i < (int)f.size(); i++)
      if (f[i][0] >= 0) {
        for (int k = 0; k < 3; k++) {
          int a = f[i][k], b = f[i][(k + 1) % 3], c = f[i][(k + 2) % 3], d = -1,
              j = -1;
          for (int r : adj[a])
            if (r > i && patch[r] == patch[i] && has(f[r], b)) {
              j = r;
              for (int u : f[j])
                if (u != a && u != b)
                  d = u;
              break;
            }
          if (d < 0 || d == c)
            continue;
          T x = {a, d, c}, y = {b, c, d};
          if (min(score(x), score(y)) <= 1.001 * min(score(f[i]), score(f[j])))
            continue;
          P m = normal(f[i]), n = normal(f[j]);
          if (dot(m, n) < .66 * sqrt(sq(m) * sq(n)) || joined(c, d))
            continue;
          P g = m + n;
          if (dot(g, normal(x)) < .7 * sqrt(sq(g) * sq(normal(x))) ||
              dot(g, normal(y)) < .7 * sqrt(sq(g) * sq(normal(y))))
            continue;
          if (dot(ref[i], normal(x)) < .55 * sqrt(sq(ref[i]) * sq(normal(x))) ||
              dot(ref[j], normal(y)) < .55 * sqrt(sq(ref[j]) * sq(normal(y))))
            continue;
          replace(i, x);
          replace(j, y);
          break;
        }
      }
  }
  void run(int passes) {
    adj.resize(p.size());
    for (T t : f)
      ref.push_back(normal(t));
    for (int i = 0; i < (int)f.size(); i++)
      for (int u : f[i])
        adj.at(u).push_back(i);
    for (int step = 0; step < passes; step++) {
      vector<Edge> e;
      for (T t : f)
        if (t[0] >= 0)
          for (int k = 0; k < 3; k++) {
            int a = t[k], b = t[(k + 1) % 3];
            if (a >= b)
              continue;
            double size = .5 * (h[a] + h[b]),
                   d = sq(p[a] - p[b]) / (size * size);
            if (d < .74 * .74)
              e.push_back({d, a, b});
          }
      sort(e.begin(), e.end(), [](Edge a, Edge b) { return a.len < b.len; });
      vector<bool> used(p.size());
      int count = 0;
      for (auto q : e)
        if (!used[q.a] && !used[q.b] && collapse(q.a, q.b)) {
          used[q.a] = used[q.b] = true;
          count++;
        }
      flip();
      if (!count)
        break;
    }
    flip();
    flip();
  }
};
template <class S, class V> void readbuf(S &s, V &v, int n) {
  v.resize(n);
  s.read(reinterpret_cast<char *>(v.data()), n * sizeof(v[0]));
}
template <class S, class V> void writebuf(S &s, V &v) {
  s.write(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(v[0]));
}
int main() try {
  static_assert(sizeof(P) == 24 && sizeof(T) == 12,
                "packed connectivity required");
  ifstream in("tri.bin", ios::binary);
  in.exceptions(ios::failbit | ios::badbit);
  T header;
  in.read(reinterpret_cast<char *>(&header), sizeof(header));
  int n = header[0], m = header[1];
  if (n < 4 || m < 4 || header[2] < 0)
    throw runtime_error("invalid header");
  Surface s;
  readbuf(in, s.p, n);
  readbuf(in, s.f, m);
  readbuf(in, s.h, n);
  readbuf(in, s.patch, m);
  readbuf(in, s.rim, n);
  s.run(header[2]);
  ofstream out("coarse.bin", ios::binary);
  out.exceptions(ios::failbit | ios::badbit);
  writebuf(out, s.p);
  writebuf(out, s.f);
  writebuf(out, s.h);
  return 0;
} catch (const exception &e) {
  cerr << e.what() << endl;
  return 1;
}
