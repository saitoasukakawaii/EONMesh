// Conforming Hex8 audit. Reference cell [0,1]^3 in VTK/Gmsh ordering.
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

using Hex = array<int, 8>;
using Quad = array<int, 4>;
struct Face {
  Quad q;
  int id;
  bool operator<(const Face &other) const { return q < other.q; }
};
constexpr int faces[6][4] = {{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4},
                             {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}};
constexpr int X[] = {1, 0, 3, 2, 5, 4, 7, 6}, Y[] = {3, 2, 1, 0, 7, 6, 5, 4};
double scaled(const Hex &h, const vector<P> &p) {
  double low = 1;
  for (int i = 0; i < 8; i++) {
    P a = p[h[i]], u = p[h[X[i]]] - a, v = p[h[Y[i]]] - a, w = p[h[i ^ 4]] - a;
    double det = dot(u, cross(v, w)) * (((i % 2) ^ (i / 4)) ? -1 : 1);
    low = min(low, det / sqrt(max(1.e-100, sq(u) * sq(v) * sq(w))));
  }
  return low;
}
// Tighten a conservative lower bound by restricting the determinant
// polynomial to reference subintervals. No mesh entity is created.
static double lowerBound(const double *b, int depth = 0) {
  double low = *min_element(b, b + 27);
  if (low > 0 || depth == 12)
    return low;
  // A nonpositive corner is an actual point witness.
  for (int i : {0, 2, 6, 8, 18, 20, 24, 26})
    if (b[i] <= 0)
      return low;
  constexpr int axes[] = {1, 3, 9};
  int stride = axes[depth % 3];
  double left[27], right[27];
  for (int i = 0; i < 27; ++i)
    if ((i / stride) % 3 == 1) {
      int a = i - stride, c = i + stride;
      left[a] = b[a];
      right[c] = b[c];
      left[i] = .5 * (b[a] + b[i]);
      right[i] = .5 * (b[i] + b[c]);
      left[c] = right[a] = .5 * (left[i] + right[i]);
    }
  double l = lowerBound(left, depth + 1);
  if (l <= 0)
    return low;
  double r = lowerBound(right, depth + 1);
  return r <= 0 ? low : min(l, r);
}
// Return a conservative minimum over the entire reference cell. The tensor
// coefficients are retained for use in the adjoint of the optimizer.
double bernstein(const array<P, 8> &a, double (&det)[27], double &volume,
                 double &low) {
  low = 1.e100;
  volume = 0.;
  // Trilinear geometry gives a tensor triquadratic determinant. Integrate
  // exactly by Simpson's rule, then bound it everywhere via Bernstein.
  P u = a[1] - a[0], v = a[3] - a[0], w = a[4] - a[0];
  P uv = a[2] - a[3] - u, uw = a[5] - a[4] - u, vw = a[7] - a[4] - v;
  P uvw = a[6] - a[7] - u - uw - uv;
  for (int k = 0; k < 3; k++)
    for (int j = 0; j < 3; j++)
      for (int i = 0; i < 3; i++) {
        double x = .5 * i, y = .5 * j, z = .5 * k;
        P dx = u + uv * y + uw * z + uvw * (y * z),
          dy = v + uv * x + vw * z + uvw * (x * z),
          dz = w + uw * x + vw * y + uvw * (x * y);
        double d = dot(dx, cross(dy, dz));
        low = min(low, d);
        volume += d * (i == 1 ? 4 : 1) * (j == 1 ? 4 : 1) * (k == 1 ? 4 : 1);
        det[i + 3 * j + 9 * k] = d;
      }
  for (int stride : {1, 3, 9})
    for (int i = 0; i < 27; i++)
      if (i / stride % 3 == 1)
        det[i] = 2 * det[i] - .5 * (det[i - stride] + det[i + stride]);
  volume /= 216.;
  return low > 0 ? lowerBound(det) : *min_element(det, det + 27);
}
double boundOf(const Hex &h, const vector<P> &p) {
  array<P, 8> a;
  for (int i = 0; i < 8; ++i)
    a[i] = p[h[i]];
  double d[27], vol, low;
  return bernstein(a, d, vol, low);
}
struct Grid {
  vector<P> p;
  vector<Hex> h;
  vector<int> layer, parent, labels;
  vector<Quad> skin;
  int root(int i) {
    while (parent[i] != i) {
      parent[i] = parent[parent[i]];
      i = parent[i];
    }
    return i;
  }
  void join(int a, int b) {
    int u = root(a), v = root(b);
    if (u != v)
      parent[max(u, v)] = min(u, v);
  }
  Quad get(int id) {
    if (id < 0)
      return skin[-1 - id];
    auto w = faces[id % 6];
    const auto &c = h[id / 6];
    return {c[w[0]], c[w[1]], c[w[2]], c[w[3]]};
  }
  void topology(bool layered = true) {
    vector<Face> all;
    all.reserve(h.size() * 6 + skin.size());
    parent.resize(h.size());
    for (int i = 0; i < (int)h.size(); i++)
      parent[i] = i;
    for (int i = -(int)skin.size(); i < 6 * (int)h.size(); i++) {
      Quad key = get(i);
      sort(key.begin(), key.end());
      all.push_back({key, i});
    }
    if (all.size() % 2)
      throw runtime_error("odd number of faces");
    sort(all.begin(), all.end());
    int max_layer = *max_element(layer.begin(), layer.end());
    if (!layered && max_layer != 0)
      throw runtime_error("unexpected layers on unlayered block");
    int bottom = 0;
    for (size_t i = 0; i < all.size(); i += 2) {
      int a = all[i].id, b = all[i + 1].id;
      if (a > b)
        swap(a, b);
      if (b < 0 || all[i].q != all[i + 1].q ||
          (i > 0 && all[i - 1].q == all[i].q))
        throw runtime_error("non-manifold, missing or duplicated face");
      Quad s = get(a), t = get(b);
      int j = int(find(t.begin(), t.end(), s[0]) - t.begin());
      for (int k = 1; k < 4; k++)
        if (t[(j + (a < 0 ? k : 4 - k)) % 4] != s[k])
          throw runtime_error("face orientation or quad cycle mismatch");
      if (a >= 0)
        join(a / 6, b / 6);
      for (int r : {a, b}) {
        if (r < 0)
          continue;
        int other = r == a ? b : a;
        int z = layer[r / 6], face = r % 6;
        int l = other < 0 ? -1 : layer[other / 6];
        if (other < 0 && labels[-1 - other] == 3) {
          if (layered && (z != 1 || face != 1))
            throw runtime_error("unlayered wall face");
          bottom++;
        }
        if (!z)
          continue;
        if (face == 0 && l != (z == max_layer ? 0 : z + 1))
          throw runtime_error("broken inner column");
        if (face == 1 &&
            (z == 1 ? (other >= 0 || labels[-1 - other] != 3) : l != z - 1))
          throw runtime_error("broken wall column");
        if (face > 1 && other >= 0 && l != z)
          throw runtime_error("layer side mismatch");
      }
    }
    for (int j = 0; j < (int)h.size(); j++)
      if (root(j) != 0)
        throw runtime_error("disconnected volume");
    if (!bottom)
      throw runtime_error("no wall");
  }
  // Every column moves as one line segment with its outer endpoint pinned.
  void improve(double limit, double minOffset) {
    int n = p.size();
    vector<int> key(n), outer(n, -1);
    vector<bool> fix(n);
    for (int i = 0; i < n; i++)
      key[i] = i;
    for (int level = *max_element(layer.begin(), layer.end()); level >= 1;
         --level)
      for (size_t j = 0; j < h.size(); j++)
        if (layer[j] == level)
          for (int k = 0; k < 4; k++) {
            int r = key[h[j][k]], top = h[j][k + 4];
            key[top] = r;
            if (level == 1)
              outer[r] = top;
          }
    for (size_t j = 0; j < skin.size(); j++)
      if (labels[j] != 3)
        for (int i : skin[j])
          fix[key[i]] = true;
    vector<int> map(n, -1);
    vector<vector<int>> star, nodes;
    vector<int> ids;
    for (auto &t : h)
      if (scaled(t, p) < .242)
        for (int v : t) {
          int i = key[v];
          if (fix[i] || map[i] >= 0)
            continue;
          map[i] = ids.size();
          ids.push_back(i);
          star.emplace_back();
          nodes.emplace_back();
        }
    for (int i = 0; i < n; i++)
      if (map[key[i]] >= 0)
        nodes[map[key[i]]].push_back(i);
    for (int j = 0; j < (int)h.size(); j++)
      for (int v : h[j]) {
        int i = map[key[v]];
        if (i >= 0 && (star[i].empty() || star[i].back() != j))
          star[i].push_back(j);
      }
    auto initial = p;
    // Moving one endpoint may rotate the whole wall quad. Check all four
    // corners against the full wall-to-core projection before accepting.
    auto height = [&](const Hex &cell, int k, const vector<P> &points) {
      int u = cell[4 + k], a = cell[4 + (k + 1) % 4], b = cell[4 + (k + 3) % 4];
      P normal = cross(points[a] - points[u], points[b] - points[u]);
      double area = sqrt(sq(normal));
      return area > 0 ? dot(points[u] - points[key[u]], normal) / area : -1.;
    };
    // Per-column transverse correction for isolated re-entrant creases.
    // Keep caps and rims fixed and limit wall displacement in mm.
    vector<P> delta(ids.size(), P{0, 0, 0});
    const P axis[] = {{1, 0, 0},           {0, 1, 0},
                      {0, 0, 1},           {.577, .577, .577},
                      {.577, .577, -.577}, {-.577, .577, .577},
                      {.577, -.577, .577}};
    for (int round = 0; round < 16; round++)
      for (size_t i = 0; i < ids.size(); i++) {
        int u = ids[i], w = outer[u];
        auto move = [&](P q, P offset) {
          for (int v : nodes[i]) {
            double r = w < 0 ? 1.
                             : sqrt(sq(initial[v] - initial[w]) /
                                    sq(initial[u] - initial[w]));
            p[v] = initial[v] + (q - initial[u]) * r + offset * (1 - r);
          }
        };
        auto score = [&](double low) {
          double ret = 1;
          for (int t : star[i]) {
            if (minOffset > 0 && layer[t] == 1)
              for (int k = 0; k < 4; ++k)
                if (height(h[t], k, p) < min(minOffset, height(h[t], k, initial)) - 1.e-12)
                  return -1.;
            ret = min(ret, scaled(h[t], p));
            if (ret < low)
              break;
          }
          return ret;
        };
        double best = score(-1.);
        if (best >= .242)
          continue;
        double rad = 1.e20;
        for (int j : star[i])
          for (int v : h[j])
            if (v != u && key[v] != u)
              rad = min(rad, sq(p[u] - p[v]));
        rad = .24 * sqrt(rad);
        P q = p[u];
        for (int step = 0; step < 5; step++, rad *= .46) {
          P center = q;
          for (auto d : axis)
            for (double a : {-1., 1.}) {
              P trial = center + d * (a * rad);
              if (w >= 0 &&
                  (sq(trial - initial[w] - delta[i]) >
                       limit * limit * 1.00000001 ||
                   sq(trial - initial[u]) > .09 * sq(initial[u] - initial[w])))
                continue;
              move(trial, delta[i]);
              double r = score(best);
              if (r > best + 1.e-8) {
                q = trial;
                best = r;
              }
            }
          if (best >= .242)
            break;
        }
        move(q, delta[i]);
        if (w >= 0 && best < .23 && round >= 2) {
          double size = sqrt(sq(initial[w] - initial[u]));
          double step = min(.03, .17 * size);
          for (int k = 0; k < 5; k++, step *= .46) {
            P d0 = delta[i], q0 = q;
            for (P d : axis)
              for (double sign : {-1., 1.})
                for (double fraction : {.0, 1.}) {
                  P trial = d0 + d * (step * sign),
                    inside = q0 + d * (step * sign * fraction);
                  if (sq(trial) > .12 * .12 ||
                      sq(inside - initial[w] - trial) >
                          limit * limit * 1.0000001 ||
                      sq(inside - initial[w] - trial) < .42 * size * size)
                    continue;
                  move(inside, trial);
                  double r = score(best);
                  if (r > best + 1.e-8) {
                    q = inside;
                    delta[i] = trial;
                    best = r;
                  }
                }
            if (best >= .242)
              break;
          }
          move(q, delta[i]);
        }
      }
  }
  array<double, 5> metrics(const Hex &cell) const {
    array<P, 8> a;
    for (int i = 0; i < 8; i++)
      a[i] = p[cell[i]];
    double lo = 1e100, hi = 0, det[27], volume = 0, low = 1e100;
    for (int i = 0; i < 8; i++)
      for (int j : {X[i], Y[i], i ^ 4}) {
        double e = sq(a[i] - a[j]);
        lo = min(lo, e);
        hi = max(hi, e);
      }
    const double bound = bernstein(a, det, volume, low);
    return {scaled(cell, p), volume, sqrt(hi / lo), low, bound};
  }
  // Fixed-connectivity stages. Keep all skin nodes and every layer node
  // (including the common core front) bitwise fixed.
  void smoothCore(int passes, double target, double fraction) {
    vector<bool> pinned(p.size());
    for (const auto &q : skin)
      for (int i : q)
        pinned[i] = true;
    for (size_t j = 0; j < h.size(); ++j)
      if (layer[j])
        for (int i : h[j])
          pinned[i] = true;
    vector<vector<int>> star(p.size());
    for (size_t j = 0; j < h.size(); ++j)
      for (int i : h[j])
        if (!pinned[i])
          star[i].push_back(j);
    const auto base = p;
    // Inverse Frobenius condition number of a corner edge matrix,
    // normalized to 1 for a cube. No preferred aspect ratio in the layers.
    auto condition = [&](const Hex &cell) {
      double result = 1;
      for (int j = 0; j < 8; ++j) {
        P a = p[cell[j]], u = p[cell[X[j]]] - a, v = p[cell[Y[j]]] - a,
          w = p[cell[j ^ 4]] - a;
        P r = cross(v, w);
        double den = (sq(u) + sq(v) + sq(w)) *
                     (sq(r) + sq(cross(w, u)) + sq(cross(u, v)));
        result = min(result, den > 0 ? 3 * abs(dot(u, r)) / sqrt(den) : 0.);
      }
      return result;
    };
    struct Score {
      int bad = 0;
      double bound = 1.e100, sj = 1, shape = 1, sum = 0;
    };
    // First restore positive lower bounds, then smooth globally, then
    // restrict the search to stars below the requested corner threshold.
    for (int stage = 0; stage < 3; ++stage)
      for (int round = 0; round < (stage == 1 ? 1 : passes); ++round) {
        int changed = 0;
        for (int i = 0; i < (int)p.size(); ++i) {
          if (star[i].empty())
            continue;
          auto score = [&]() {
            Score s;
            for (int j : star[i]) {
              const auto m = metrics(h[j]);
              if (!isfinite(m[4]) || !isfinite(m[0]) || !isfinite(m[2]))
                throw runtime_error("nonfinite Hex8 trial");
              s.bad += m[4] <= 0;
              s.bound = min(s.bound, m[4]);
              s.sj = min(s.sj, m[0]);
              double q = condition(h[j]);
              s.shape = min(s.shape, q);
              s.sum += q + m[0];
            }
            return s;
          };
          Score best = score();
          if ((stage == 0 && !best.bad) || (stage > 0 && best.bad) ||
              (stage == 2 && best.sj >= target))
            continue;
          vector<int> near;
          P weighted{};
          double volume = 0;
          for (int j : star[i]) {
            const auto &cell = h[j];
            int k = int(find(cell.begin(), cell.end(), i) - cell.begin());
            for (int v : {X[k], Y[k], k ^ 4})
              near.push_back(cell[v]);
            double weight = abs(metrics(cell)[1]);
            for (int v : cell)
              weighted = weighted + (p[v] - p[i]) * (weight / 8);
            volume += weight;
          }
          sort(near.begin(), near.end());
          near.erase(unique(near.begin(), near.end()), near.end());
          P mean{};
          double limit = 1.e100;
          for (int v : near) {
            mean = mean + (p[v] - p[i]) * (1. / near.size());
            limit = min(limit, sqrt(sq(base[v] - base[i])) * fraction);
          }
          P old = p[i], next = old;
          auto attempt = [&](P delta) {
            for (double alpha : {1., .5, .25, .125}) {
              P offset = old - base[i] + delta * alpha;
              double len = sqrt(sq(offset));
              if (len > limit)
                offset = offset * (limit / len);
              p[i] = base[i] + offset;
              Score s = score();
              bool accept;
              if (best.bad)
                accept = s.bad < best.bad || (s.bad == best.bad && s.bound > best.bound);
              else
                accept = !s.bad && s.sj >= best.sj && s.shape >= best.shape &&
                         s.sum > best.sum + 1.e-10;
              if (accept) {
                best = s;
                next = p[i];
              }
            }
          };
          attempt(mean);
          if (volume > 0)
            attempt(weighted * (1. / volume));
          if (stage != 1)
            for (int k = 0; k < 3; ++k)
              for (double sign : {-1., 1.}) {
                P axis{};
                axis[k] = sign * limit * pow(.5, round);
                attempt(axis);
              }
          p[i] = next;
          changed += next != old;
        }
        if (!changed)
          break;
      }
    for (const auto &cell : h)
      if (!(metrics(cell)[4] > 0))
        throw runtime_error("fixed Hex8 smoothing left unresolved Jacobians");
  }
  void quality() {
    ofstream out("quality.bin", ios::binary);
    out.exceptions(ios::badbit | ios::failbit);
    for (auto cell : h) {
      auto data = metrics(cell);
      out.write(reinterpret_cast<char *>(data.data()), sizeof(double) * data.size());
    }
  }
};
template <class V> void fetch(ifstream &s, V &v, int n) {
  v.resize(n);
  s.read(reinterpret_cast<char *>(v.data()), n * sizeof(v[0]));
}
#ifndef EONMESH_HEX_LIBRARY
int main() try {
  ifstream f("check.bin", ios::binary);
  f.exceptions(ios::failbit | ios::badbit);
  T a;
  f.read(reinterpret_cast<char *>(&a), sizeof(a));
  Grid g;
  fetch(f, g.p, a[0]);
  fetch(f, g.h, a[1]);
  fetch(f, g.layer, a[1]);
  fetch(f, g.skin, a[2]);
  fetch(f, g.labels, a[2]);
  int unlayered;
  f.read(reinterpret_cast<char *>(&unlayered), sizeof(unlayered));
  if (a[3] != 0) {
    if (a[3] > 0) {
      double minOffset;
      f.read(reinterpret_cast<char *>(&minOffset), sizeof(minOffset));
      g.improve(a[3] / 1e6, minOffset);
    } else {
      g.topology(!unlayered);
      array<double, 2> options;
      f.read(reinterpret_cast<char *>(options.data()), sizeof(options));
      g.smoothCore(-a[3], options[0], options[1]);
    }
    ofstream out("moved.bin", ios::binary);
    out.exceptions(ios::failbit | ios::badbit);
    out.write(reinterpret_cast<char *>(g.p.data()), sizeof(P) * g.p.size());
  } else {
    g.topology(!unlayered);
    g.quality();
  }
  return 0;
} catch (const exception &e) {
  cerr << e.what() << endl;
  return 1;
}
#endif
