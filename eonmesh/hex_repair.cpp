// Local max-min correction for Q1 Hex8 after the final wall spacing is set.
// A layer column is a single DOF in this search. Its rotation leaves every
// individual edge length invariant. Cell ordering does not affect tracing.
#define EONMESH_HEX_LIBRARY
#include "hex_check.cpp"
#include "hex_project.cpp"
#include <numeric>

#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

using Vec = vector<P>;
constexpr P searchDirs[] = {{1, 0, 0},
                            {0, 1, 0},
                            {0, 0, 1},
                            {.57735, .57735, .57735},
                            {.57735, .57735, -.57735},
                            {-.57735, .57735, .57735},
                            {.57735, -.57735, .57735}};

struct Stars {
  Grid mesh;
  vector<int> key, wall, idx, ids;
  vector<vector<int>> star, column;
  vector<vector<int>> colors;
  vector<double> fraction, length, scale, margin, cornerMargin;
  Vec origin, normal;
  vector<Vec> slip;
  vector<int> pinned;
  double target, maxSlip;
  bool combined;
  // FSI feasibility search. Quantities are oriented so that a nonpositive
  // residual means the requested bound holds. Preserve the extrema observed
  // at initialization, and never turn a passing cell into a failing one.
  using Gaps = array<double, 32>;
  // Optional fixed-wall repair of a graded profile. Slots 17..19 hold
  // signed physical gaps, 20 is a 12-bit edge mask, 21 an edge merit.
  // Projected modes bound each size extreme separately.  A wall-only
  // stage may translate whole columns in their original tangent planes.
  double bands[7]{};
  bool projected = false, tilt = false;
  bool slideWall() const { return projected && maxSlip > 0.; }
  Vec tangentNormal, anchor;
  bool sizing() const { return bands[4] > 0.; }
  static double gap(double h, double a, double b) { return max(a - h, h - b); }
  static double offSize(double d, double width) {
    if (d <= 0.)
      return 0.;
    double t = d * d;
    return .45 + t / (t + width * width) + 1.25 * t;
  }
  void sizeGaps(const P (&a)[8], Gaps &v) const {
    // The surface integral of x dot n over a bilinear face equals
    // its centre dotted with the cross product of its two diagonals / 2.
    double volume = 0., mean = 0., score = 0.;
    for (const auto &f : faces)
      volume += dot(a[f[0]] + a[f[1]] + a[f[2]] + a[f[3]],
                    cross(a[f[2]] - a[f[0]], a[f[3]] - a[f[1]]));
    const double lo = bands[0], hi = bands[1];
    const double eq = cbrt(volume / 24.);
    v[17] = gap(eq, lo, hi);
    v[22] = lo - eq;
    v[23] = eq - hi;
    int mask = 0, k = 0;
    for (int i = 0; i < 8; i++)
      for (int j : {X[i], Y[i], i ^ 4})
        if (j > i) {
          const double h = sqrt(sq(a[i] - a[j])), d = gap(h, lo, hi);
          mean += h;
          v[24] = max(v[24], lo - h);
          v[25] = max(v[25], h - hi);
          if (d > 1.e-11)
            mask |= 1 << k;
          score += offSize(d, .065);
          ++k;
        }
    v[18] = gap(mean / 12., lo, hi);
    v[26] = lo - mean / 12.;
    v[27] = mean / 12. - hi;
    v[20] = mask;
    v[21] = score;
  }
  bool needsMove(const Gaps &v) const {
    return failed(v) ||
           (sizing() && (v[17] > 0. || v[18] > 0. || v[19] > 0. || v[21] > 0.));
  }
  bool sizeRetained(const Gaps &before, const Gaps &after) const {
    if (projected)
      for (int k = 22; k < 32; k++)
        if (after[k] > worst[k] + 1.e-11)
          return false;
    for (int i = 17; i <= 19; i++)
      if (before[i] <= 1.e-11 && after[i] > max(-1.e-8, before[i]) + 1.e-13)
        return false;
    return (int(after[20]) & ~int(before[20])) == 0;
  }
  bool each = false, alignColumns = false;
  Gaps worst{};
  double pitch = 0.;
  bool guarded = false;
  double minDet = 1.e100;
  Gaps violations(int cell) const {
    const auto &h = mesh.h[cell];
    P a[8];
    for (int j = 0; j < 8; ++j)
      a[j] = mesh.p[h[j]] - mesh.p[h[0]];
    bool core = mesh.layer[cell] == 0;
    const double eps = 1.e-60;
    // v[0..10] bound FSI metrics, v[11] is reserved for wall alignment.
    // Jacobian positivity is checked via Bernstein before acceptance.
    Gaps v;
    v.fill(-1.);
    v[30] = -1.e100;
    if (sizing() && core)
      sizeGaps(a, v);
    double lo = 1.e100, hi = 0.;
    double sj = 1., small = 1.e100, large = 0.;
    double condition = 1., shape = 1., acute = -1., obtuse = -1.;
    double cosine = 1.;
    for (int j = 0; j < 4; ++j) {
      double d = sq(a[j] - a[4 + ((j + 2) % 4)]);
      lo = min(lo, d);
      hi = max(hi, d);
    }
    v[0] = .8 - sqrt(lo / max(hi, eps));
    for (int j = 0; j < 8; ++j) {
      P u = a[X[j]] - a[j], b = a[Y[j]] - a[j], c = a[j ^ 4] - a[j];
      const double r = sq(u), t = sq(b), w = sq(c);
      const double d = dot(u, cross(b, c)) * (((j % 2) ^ (j / 4)) ? -1. : 1.);
      sj = min(sj, d / sqrt(max(eps, r * t * w)));
      if (core || each) {
        const double tr = r + t + w;
        small = min(small, min(r, min(t, w)));
        large = max(large, max(r, max(t, w)));
        double cof = sq(cross(u, b)) + sq(cross(u, c)) + sq(cross(b, c));
        condition = min(condition, 3. * d / sqrt(max(eps, tr * cof)));
        shape = min(shape, d / sqrt(max(eps, tr * tr * tr / 27.)));
      }
    }
    v[1] = .7 - sj;
    v[16] =
        v[1]; // Shear uses corners, scaled Jacobian also includes the centre.
    if (core) {
      v[2] = 1. / 3. - sqrt(small / max(eps, large));
      v[3] = .5 - sqrt(3. * small / max(eps, hi));
      v[4] = .25 - condition;
      v[5] = .6 * sqrt(.6) - shape;
    } else if (each) {
      v[12] = .25 - sqrt(small / max(eps, large));
      v[13] = .25 - sqrt(3. * small / max(eps, hi));
      v[14] = .125 - condition;
      v[15] = .3 * sqrt(.3) - shape;
    }
    // Mean derivatives and mixed derivatives in reference coordinates.
    P e[3] = {a[1] + a[2] + a[5] + a[6] - (a[0] + a[3] + a[4] + a[7]),
              a[2] + a[3] + a[6] + a[7] - (a[0] + a[1] + a[4] + a[5]),
              a[4] + a[5] + a[6] + a[7] - (a[0] + a[1] + a[2] + a[3])};
    P b[3] = {a[0] + a[2] + a[4] + a[6] - (a[1] + a[3] + a[5] + a[7]),
              a[0] + a[1] + a[6] + a[7] - (a[2] + a[3] + a[4] + a[5]),
              a[0] + a[3] + a[5] + a[6] - (a[1] + a[2] + a[4] + a[7])};
    double s[3] = {sq(e[0]), sq(e[1]), sq(e[2])};
    v[1] = max(v[1], .7 - dot(e[0], cross(e[1], e[2])) /
                              sqrt(max(eps, s[0] * s[1] * s[2])));
    for (int j = 0; j < 3; ++j) {
      int k = (j + 1) % 3;
      v[6] = max(v[6], abs(dot(e[j], e[k])) / sqrt(max(eps, s[j] * s[k])) - .3);
      v[7] = max(v[7], sqrt(sq(b[j]) / max(eps, min(s[j], s[k]))) - .2);
    }
    for (auto &face : faces) {
      P n[4];
      for (int j = 0; j < 4; ++j) {
        P u = a[face[(j + 1) % 4]] - a[face[j]];
        P r = a[face[(j + 3) % 4]] - a[face[j]];
        double c = dot(u, r) / sqrt(max(eps, sq(u) * sq(r)));
        acute = max(acute, c);
        obtuse = max(obtuse, -c);
        P q = cross(u, r);
        n[j] = q * (1. / sqrt(max(eps, sq(q))));
      }
      cosine = min(cosine, min(dot(n[0], n[2]), dot(n[1], n[3])));
    }
    v[8] = .95 - cosine * cosine * cosine;
    v[9] = acute - .5;
    v[10] = obtuse - .5;
    if (mesh.layer[cell] == 1) {
      P q = cross(a[6] - a[4], a[7] - a[5]);
      double h = 0.;
      for (int j = 0; j < 4; ++j)
        h += sqrt(sq(a[j + 4] - a[j]));
      v[11] = .95 - dot(q, e[2]) / max(eps, h * sqrt(sq(q)));
      if (sizing())
        v[19] = gap(dot(q, e[2]) / (4. * max(eps, sqrt(sq(q)))), bands[2],
                    bands[3]);
      if (projected) {
        const double height = dot(q, e[2]) / (4. * max(eps, sqrt(sq(q))));
        v[30] = -height;
        v[31] = height;
      }
      if (slideWall()) {
        double score = 0.;
        int mask = 0;
        for (int j = 0; j < 4; ++j) {
          double t = sqrt(sq(a[4 + j] - a[4 + (j + 1) % 4]));
          double d = gap(t, bands[5], bands[6]);
          if (d > 1.e-11)
            mask |= 1 << j;
          score += offSize(d, .045);
          v[28] = max(v[28], bands[5] - t);
          v[29] = max(v[29], t - bands[6]);
        }
        v[20] = mask;
        v[21] = score;
      }
    }
    return v;
  }
  static bool failed(const Gaps &v) {
    for (int j = 0; j < 11; ++j)
      if (v[j] > 1.e-12)
        return true;
    return false;
  }
  // A stricter final pass preserves each criterion separately, including
  // general limits on the intentionally stretched boundary-layer cells.
  // The second cut in each normalized residual is the general limit.
  static constexpr double secondary[11] = {.15,
                                           .2,
                                           1. / 12.,
                                           .25,
                                           .125,
                                           .3004412342933402,
                                           .2,
                                           .2,
                                           .05,
                                           .2071067811865475,
                                           .2071067811865475};
  static double perCriterion(const Gaps &v) {
    double score = 0.;
    for (int k = 0; k < 11; ++k) {
      const double scale = (k == 2 || k == 4) ? .013 : k == 8 ? .017 : .028;
      double gap = max(0., v[k] + .0001);
      double z = gap * gap;
      score += (z / (z + scale * scale) + (v[k] > 0. ? .7 : 0.));
      if (v[k] > secondary[k])
        score += .15;
    }
    return score;
  }
  double penalty(const Gaps &v) const {
    constexpr double weights[] = {2., 1., 3., 1., 2., 1., 1., .45, .42, 1., 1.};
    double e = 0.;
    for (int j = 0; j < 11; ++j) {
      double d = max(0., v[j] + .00012);
      e += weights[j] * d * d;
    }
    // Secondary one-sided penalties avoid concentrating a large distortion
    // on a few cells near junctions. These do not change the pass limits.
    constexpr double warn[] = {.31, .295, .16, .265, .095, .32,
                               .41, .46,  .37, .355, .355, .235};
    constexpr double coeff[] = {24., 81., 100., 56.,  172., 62.,
                                34., 14., 6.,   145., 145., 33.};
    double guard = 0.;
    if (sizing() && slideWall() && v[19] > -1.)
      guard += bands[4] * (2. * offSize(v[19], .016) + max(0., v[21]));
    else if (sizing())
      guard += bands[4] * (offSize(v[17], .042) + .55 * offSize(v[18], .047) +
                           2. * offSize(v[19], .016) + .11 * max(0., v[21]));
    for (int j = 0; j < 12; ++j) {
      double d = max(0., v[j] - warn[j]);
      guard += coeff[j] * d * d;
    }
    double t = max(0., v[11]);
    if (each)
      return perCriterion(v) + 1.5 * guard + .18 * log1p(450. * e) + .6 * e +
             (failed(v) ? 1.2 : 0.) + 12. * t * t;
    return guard + log1p(1150. * e) + 1.8 * e + (failed(v) ? .12 : 0.) +
           12. * t * t;
  }
  // Auxiliary local search merit. At 0.5 the envelope approximates
  // the general limits. Only the independent 13-field audit decides pass.
  double quality(int cell, double stop) const {
    const Hex &h = mesh.h[cell];
    const Vec &p = mesh.p;
    double low = scaled(h, p);
    if (!combined || low <= stop)
      return low;
    P a[8];
    for (int i = 0; i < 8; ++i)
      a[i] = p[h[i]];
    const double eps = 1.e-30;
    P u = a[1] + a[2] + a[5] + a[6] - (a[0] + a[3] + a[4] + a[7]);
    P v = a[2] + a[3] + a[6] + a[7] - (a[0] + a[1] + a[4] + a[5]);
    P w = a[4] + a[5] + a[6] + a[7] - (a[0] + a[1] + a[2] + a[3]);
    low = min(low, dot(u, cross(v, w)) / sqrt(max(eps, sq(u) * sq(v) * sq(w))));
    double small = 1.e100, large = 0.;
    for (int k = 0; k < 4; ++k) {
      double d = sq(a[k] - a[((k + 2) % 4) + 4]);
      small = min(small, d);
      large = max(large, d);
    }
    low = min(low, .77 * sqrt(small / max(eps, large)));
    if (low <= stop)
      return low;
    if (!mesh.layer[cell]) {
      double shortest = 1.e100, longest = 0.;
      for (int i = 0; i < 8; ++i)
        for (int j : {X[i], Y[i], i ^ 4})
          if (j > i) {
            double d = sq(a[i] - a[j]);
            shortest = min(shortest, d);
            longest = max(longest, d);
          }
      low = min(low, 2. * sqrt(shortest / max(eps, longest)));
      low = min(low, 2. * sqrt(3. * shortest / max(eps, large)));
      if (low <= stop)
        return low;
    }
    // All four corner normals on every face. No angular conversion or
    // inverse cosine is needed. Opposing normals detect a folded face.
    for (auto &face : faces) {
      P n[4];
      for (int j = 0; j < 4; ++j) {
        P x = a[face[(j + 1) % 4]] - a[face[j]],
          y = a[face[(j + 3) % 4]] - a[face[j]];
        P z = cross(x, y);
        double d = max(eps, sq(z));
        low = min(low, .7071067811865476 * sqrt(d / max(eps, sq(x) * sq(y))));
        n[j] = z * (1. / sqrt(d));
      }
      low = min(low, .255 * (1. + min(dot(n[0], n[2]), dot(n[1], n[3]))));
      if (low <= stop)
        return low;
    }
    return low;
  }
  void setup() {
    int n = mesh.p.size(), ncell = mesh.h.size();
    auto &p = mesh.p;
    key.resize(n);
    iota(key.begin(), key.end(), 0);
    idx.assign(n, -1);
    wall.assign(n, -1);
    int L = *max_element(mesh.layer.begin(), mesh.layer.end());
    vector<vector<int>> block(L + 1);
    for (int i = 0; i < ncell; ++i)
      if (mesh.layer[i])
        block.at(mesh.layer[i]).push_back(i);
    for (int l = L; l >= 1; --l)
      for (int i : block[l])
        for (int k = 0; k < 4; ++k) {
          int lo = key[mesh.h[i][k]], hi = mesh.h[i][k + 4];
          if (key[hi] != hi && key[hi] != lo)
            throw runtime_error("branching column");
          key[hi] = lo;
          if (l == 1)
            wall[lo] = hi;
        }
    for (int i = 0; i < ncell; ++i) {
      if (guarded) {
        const double lower = boundOf(mesh.h[i], p);
        if (!(lower > 0.))
          throw runtime_error(
              "FSI guard requires initially positive Jacobian bounds");
        minDet = min(minDet, lower);
        Gaps v = violations(i);
        for (int k = 0; k < 12; ++k)
          worst[k] = max(worst[k], v[k]);
        if (projected)
          for (int k = 22; k < 32; k++)
            worst[k] = max(worst[k], v[k]);
        if (slideWall()) {
          if (mesh.layer[i] != 1 || v[21] <= 0.)
            continue;
        } else if (alignColumns) {
          if (mesh.layer[i] != 1 || v[11] < -.04998)
            continue;
        } else if (pitch > 0.) {
          if (mesh.layer[i] != 1)
            continue;
          bool off = false;
          for (int j = 4; j < 8; ++j) {
            int a = mesh.h[i][j], b = mesh.h[i][4 + (j + 1) % 4];
            if (abs(sqrt(sq(mesh.p[a] - mesh.p[b])) - pitch) > .097 * pitch)
              off = true;
          }
          if (!off)
            continue;
        } else if (!needsMove(v))
          continue;
      } else if (quality(i, -2.) >= target)
        continue;
      for (int j : mesh.h[i]) {
        int r = key[j];
        if (idx[r] < 0) {
          idx[r] = ids.size();
          ids.push_back(r);
        }
      }
    }
    // Cache a minimal relative margin before optimizing any star. In
    // particular a better corner cannot close an interior Bernstein margin.
    margin.assign(ncell, 0.);
    if (combined)
      cornerMargin.assign(ncell, 0.);
    for (int i = 0; i < ncell; ++i) {
      for (int j : mesh.h[i])
        if (idx[key[j]] >= 0) {
          const double base = max(0., boundOf(mesh.h[i], p));
          margin[i] = guarded ? max(minDet, .5 * base) : .1 * base;
          if (combined)
            cornerMargin[i] = min(.31, .965 * scaled(mesh.h[i], p));
          break;
        }
    }
    star.resize(ids.size());
    column.resize(ids.size());
    slip.resize(ids.size());
    scale.resize(ids.size());
    length.resize(ids.size(), 1.);
    origin.resize(ids.size());
    if (slideWall()) {
      tangentNormal.resize(ids.size());
      anchor.resize(ids.size());
    }
    fraction.assign(n, 1.);
    for (int i = 0; i < ncell; ++i)
      for (int j : mesh.h[i]) {
        int s = idx[key[j]];
        if (s >= 0 && (star[s].empty() || star[s].back() != i))
          star[s].push_back(i);
      }
    for (int i = 0; i < n; ++i) {
      int r = key[i], s = idx[r];
      if (s >= 0 && wall[r] >= 0)
        column[s].push_back(i);
    }
    vector<int> color(ids.size(), -1), used;
    for (size_t s = 0; s < ids.size(); ++s) {
      int i = ids[s], w = wall[i];
      origin[s] = p[i];
      double r2 = 1.e90;
      for (int j : star[s])
        for (int v : mesh.h[j]) {
          int root = key[v], t = idx[root];
          if (root != i)
            r2 = min(r2, sq(p[i] - p[root]));
          if (t >= 0 && color[t] >= 0)
            used[color[t]] = int(s);
        }
      int a = 0;
      while (a < (int)used.size() && used[a] == (int)s)
        ++a;
      if (a == (int)used.size()) {
        used.push_back(-1);
        colors.emplace_back();
      }
      color[s] = a;
      colors[a].push_back(int(s));
      scale[s] = sqrt(r2);
      if (w >= 0) {
        length[s] = sqrt(sq(p[i] - p[w]));
        for (int v : column[s]) {
          double t = sqrt(sq(p[v] - p[w])) / length[s];
          if (!isfinite(t) || t > 1.0000001 ||
              sq(p[v] - p[w] - (p[i] - p[w]) * t) > 1.e-16)
            throw runtime_error("non-straight layer column");
          fraction[v] = t;
        }
        scale[s] = min(scale[s], length[s]);
        if (slideWall()) {
          anchor[s] = p[w];
          if (pinned[w] || sq(normal[i]) > 0. || sq(normal[w]) > 0.)
            continue;
          P area{};
          for (int cell : star[s])
            if (mesh.layer[cell] == 1) {
              const Hex &b = mesh.h[cell];
              area = area + cross(p[b[6]] - p[b[4]], p[b[7]] - p[b[5]]);
            }
          if (sq(area) > 1.e-20)
            tangentNormal[s] = area * (1. / sqrt(sq(area)));
        } else if (maxSlip > 0. && !pinned[w] && sq(normal[i]) == 0. &&
                   sq(normal[w]) == 0.) {
          // Store absolute candidates on incident wall edges and triangle
          // medians, before any parallel move changes their coordinates.
          slip[s].push_back(p[w]);
          for (int j : star[s])
            if (mesh.layer[j] == 1) {
              const Hex &cell = mesh.h[j];
              for (auto face :
                   {array<int, 3>{4, 5, 6}, array<int, 3>{4, 6, 7}}) {
                for (int t = 0; t < 3; ++t)
                  if (cell[face[t]] == w) {
                    P a = p[cell[face[(t + 1) % 3]]] - p[w];
                    P b = p[cell[face[(t + 2) % 3]]] - p[w];
                    for (P d : {a, (a + b) * .5}) {
                      double extent =
                          min(.4, maxSlip / sqrt(max(1.e-30, sq(d))));
                      if (pitch > 0.) {
                        for (double alpha :
                             {1., .76, .55, .33, .19, .099, .055, .026, .011})
                          slip[s].push_back(p[w] + d * (alpha * extent));
                      } else {
                        for (double alpha : {1., .55, .23, .07})
                          slip[s].push_back(p[w] + d * (alpha * extent));
                      }
                    }
                  }
              }
            }
        }
      }
    }
  }
  double score(int s, double stop) const {
    double best = 1.;
    for (int j : star[s]) {
      best = min(best, quality(j, stop));
      if (best <= stop)
        return best;
    }
    return best;
  }
  void put(int s, P q) {
    int i = ids[s], w = wall[i];
    if (w < 0) {
      mesh.p[i] = q;
      return;
    }
    const P a = mesh.p[w];
    for (int v : column[s])
      if (v != w)
        mesh.p[v] = a + (q - a) * fraction[v];
  }
  double ratioError(int c, double pitch) const {
    const auto &p = mesh.p;
    double lo = 1.e100, hi = 0., height = 0.;
    auto &h = mesh.h[c];
    for (int k = 0; k < 8; ++k)
      for (int v : {X[k], Y[k], k ^ 4})
        if (k < v) {
          double d = sq(p[h[k]] - p[h[v]]);
          lo = min(lo, d);
          hi = max(hi, d);
          if (v == (k ^ 4))
            height += sqrt(d);
        }
    return abs(sqrt(hi / max(1.e-50, lo)) * height / (4. * pitch) - 1.);
  }

  // Move only non-pinned columns with no FSI failure in the full incident
  // set. Decisions use the original one-ring triangles, actual tangential
  // lengths on both faces of the first layer and all incident Hex8 cells.
  int improvePitch(int s, double trust) {
    int i = ids[s], w = wall[i];
    if (w < 0 || slip[s].empty())
      return 0;
    auto &p = mesh.p;
    const auto &cells = star[s];
    vector<int> neighbors;
    vector<double> gap;
    auto score = [&](double dev) {
      return .23 * dev * dev + .91 * min(1., dev * dev) +
             (dev > 1. ? 1.45 : 0.);
    };
    // The first cell's aspect ratio uses all twelve edges, including
    // those of the inner face. Estimate its target from measured height.
    auto ratioGap = [&](int c) { return 10. * ratioError(c, pitch); };
    vector<double> deviations;
    double start = 0.;
    double best = 0.;
    for (int c : cells) {
      if (mesh.layer[c] != 1)
        continue;
      deviations.push_back(ratioGap(c));
      for (int k = 4; k < 8; ++k)
        if (mesh.h[c][k] == w) {
          int j = mesh.h[c][4 + (k + 1) % 4];
          neighbors.push_back(j);
          double r = abs(sqrt(sq(p[j] - p[w])) - pitch) / (.1 * pitch);
          gap.push_back(r);
          best += score(r);
        }
    }
    if (neighbors.empty())
      return 0;
    for (double d : deviations)
      start += .57 * score(d);
    best += start;
    const P old = p[i], from = p[w];
    P q = old, chosen = from;
    double bound = scale[s] * trust;
    vector<Gaps> ref(cells.size());
    for (size_t j = 0; j < cells.size(); ++j) {
      ref[j] = violations(cells[j]);
      if (failed(ref[j]))
        return 0;
    }
    auto trialSafe = [&]() {
      for (size_t j = 0; j < cells.size(); ++j) {
        Gaps v = violations(cells[j]);
        for (int k = 0; k < 11; ++k)
          if (v[k] > max(-1.e-6, ref[j][k]) + 1.e-13)
            return false;
        if (v[11] > max(.045, ref[j][11]) + 1.e-10)
          return false;
        if (boundOf(mesh.h[cells[j]], p) < margin[cells[j]])
          return false;
      }
      return true;
    };
    for (P cand : slip[s]) {
      double val = 0.;
      for (size_t k = 0; k < neighbors.size(); ++k) {
        double r = abs(sqrt(sq(cand - p[neighbors[k]])) - pitch) / (.1 * pitch);
        if ((r > 1. && gap[k] <= 1.) || r > max(2.2, gap[k] + .09)) {
          val = best;
          break;
        }
        val += score(r);
      }
      if (val >= best - 1.e-6)
        continue;
      p[w] = cand;
      for (double mix : {.08, .45, 1.}) {
        P d = old - cand + (cand - from) * mix;
        if (sq(d) < 1.e-22)
          continue;
        P relocated = cand + d * (length[s] / sqrt(sq(d)));
        // Slip along the wall is limited by maxSlip. Bound the change
        // of the column vector separately, including in shallow stacks.
        const P oldRay = origin[s] - slip[s].front();
        if (sq((relocated - cand) - oldRay) > bound * bound)
          continue;
        put(s, relocated);
        double overall = val;
        int m = 0;
        for (int c : cells)
          if (mesh.layer[c] == 1) {
            double r = ratioGap(c);
            if (r > 1. && deviations[m] <= 1.) {
              overall = best;
              break;
            }
            ++m;
            overall += .57 * score(r);
          }
        if (overall < best - 1.e-6 && trialSafe()) {
          best = overall;
          chosen = cand;
          q = relocated;
        }
      }
    }
    p[w] = chosen;
    put(s, q);
    return sq(chosen - from) > 1.e-22;
  }
  static bool retainsEach(const Gaps &a, const Gaps &v) {

    for (int k = 0; k < 11; ++k) {
      if (a[k] <= 1.e-12 && v[k] > max(-1.e-7, a[k]) + 1.e-13)
        return false;
      if (a[k] <= secondary[k] + 1.e-12 &&
          v[k] > max(secondary[k] - 1.e-7, a[k]) + 1.e-13)
        return false;
    }
    for (int k = 12; k < 17; ++k)
      if (a[k] <= 1.e-12 && v[k] > max(-1.e-7, a[k]) + 1.e-13)
        return false;
    // Retain the separation of borderline elements from the lower tail.
    if ((a[1] <= .30 && v[1] > .30) || (a[8] <= .85 && v[8] > .85))
      return false;

    return true;
  }

  // Align a straight column with its local mean inward wall normal. Fixed
  // openings and the per-cell guard take priority over angular improvement.
  int orient(int s, double trust) {
    int i = ids[s], w = wall[i];
    if (w < 0 || sq(normal[w]) > 0. || sq(normal[i]) > 0.)
      return 0;
    auto &p = mesh.p;
    const auto &cells = star[s];
    auto unit = [](P a) { return a * (1. / sqrt(max(1.e-40, sq(a)))); };
    const P u = unit(p[i] - p[w]);
    P targetDir = {0., 0., 0.};
    vector<double> ratios;
    for (int c : cells)
      if (mesh.layer[c] == 1) {
        auto &h = mesh.h[c];
        P n = unit(cross(p[h[6]] - p[h[4]], p[h[7]] - p[h[5]]));
        targetDir = targetDir - n;
        ratios.push_back(ratioError(c, target));
      }
    if (sq(targetDir) < 1.e-20)
      return 0;
    P goal = unit(targetDir);
    P delta = goal - u * dot(u, goal);
    double gap = sqrt(sq(delta));
    if (gap < .001 || dot(u, goal) < .1)
      return 0;
    const P t = unit(delta);
    vector<Gaps> ref(cells.size());
    double score = 0.;
    for (size_t j = 0; j < cells.size(); ++j) {
      ref[j] = violations(cells[j]);
      score += penalty(ref[j]);
    }
    auto safe = [&]() {
      double cost = 0.;
      int l = 0;
      for (size_t j = 0; j < cells.size(); ++j) {
        Gaps v = violations(cells[j]);
        const auto &a = ref[j];
        if (!retainsEach(a, v))
          return false;
        for (int k = 0; k < 11; ++k)
          if (v[k] > worst[k] + 1.e-10)
            return false;
        if (v[1] > max(.30, a[1]) + 1.e-12 || v[8] > max(.85, a[8]) + 1.e-12)
          return false;
        if (mesh.layer[cells[j]] == 1) {
          if (v[11] > max(-.005, a[11]) + 1.e-12 ||
              v[11] > max(a[11] + .00085, -.048))
            return false;
          if (ratioError(cells[j], target) > max(.0999999, ratios[l]) + 1.e-12)
            return false;
          ++l;
        }
        cost += penalty(v);
        if (cost > score + 1.e-7 ||
            boundOf(mesh.h[cells[j]], p) < margin[cells[j]])
          return false;
      }
      return true;
    };
    const P old = p[i];
    double amount = min(gap, scale[s] * min(.09, trust) / length[s]);
    for (double h : {1., .52, .26, .12, .055, .021, .008}) {
      double a = amount * h;
      put(s, p[w] + (u * sqrt(1. - a * a) + t * a) * length[s]);
      if (safe())
        return 1;
    }
    put(s, old);
    return 0;
  }

  int guardMove(int s, double trust) {
    auto &p = mesh.p;
    int i = ids[s], w = wall[i];
    if (slideWall() && (w < 0 || sq(tangentNormal[s]) < .5))
      return 0;
    const auto &cells = star[s];
    double best = 0.;
    vector<Gaps> ref(cells.size());
    bool hasFailure = false;
    for (size_t j = 0; j < cells.size(); ++j) {
      ref[j] = violations(cells[j]);
      best += penalty(ref[j]);
      hasFailure = hasFailure || needsMove(ref[j]);
    }
    if (!hasFailure)
      return 0;
    auto scoreTrial = [&]() {
      double e = 0.;
      for (size_t j = 0; j < cells.size(); ++j) {
        Gaps v = violations(cells[j]);
        if (sizing() && !sizeRetained(ref[j], v))
          return false;
        if (each) {
          if (!retainsEach(ref[j], v))
            return false;
        } else if (!failed(ref[j])) {
          // Keep a small margin against round-off in the independent
          // audit, except in cells already on a tolerance boundary.
          for (int k = 0; k < 11; ++k)
            if (v[k] > max(-1.e-7, ref[j][k]) + 1.e-13)
              return false;
        }
        // A previously aligned column must retain at least 90 percent
        // of the edge length in the wall-normal direction.
        if (ref[j][11] <= .05 && v[11] > .05)
          return false;
        // Do not create another low-shear cell at the general limit.
        if (ref[j][1] <= .40 && v[1] > .40)
          return false;
        for (int k = 0; k < 12; ++k)
          if (v[k] > worst[k] + 1.e-10)
            return false;
        e += penalty(v);
        if (e >= best - 1.e-9)
          return false;
      }
      for (int id : cells)
        if (boundOf(mesh.h[id], p) < margin[id])
          return false;
      best = e;
      return true;
    };
    P old = p[i], q = old;
    double bound = scale[s] * trust, step = .6 * bound;
    if (projected) {
      const bool slide = slideWall();
      const P surface = slide ? p[w] : P{};
      const P axis = slide ? (old - surface) * (1. / length[s]) : P{};
      // On a tilting sweep, find the closest point to the old core
      // endpoint on the sphere of prescribed radius about the new wall
      // point. Alternate with rigid translations of the entire column.
      auto propose = [&](P x) {
        if (slide) {
          p[w] = surface + (x - old);
          if (tilt && sq(x - old) > 1.e-26)
            x = p[w] +
                (old - p[w]) * (length[s] / sqrt(max(sq(old - p[w]), 1.e-24)));
        }
        put(s, x);
      };
      if (slide)
        bound = min(bound, maxSlip);
      const double h = 1.e-6;
      LocalStep model(slide ? tangentNormal[s] : normal[i],
                      !slide && w >= 0 ? old - p[w] : P{}, bound * .97);
      vector<array<Gaps, 3>> dif(cells.size());
      for (int k = 0; k < 3; k++) {
        P test = old;
        test[k] += h;
        propose(test);
        for (size_t t = 0; t < cells.size(); ++t)
          dif[t][k] = violations(cells[t]);
      }
      propose(old);
      vector<int> around;
      for (size_t t = 0; t < cells.size(); ++t) {
        const Gaps &base = ref[t];
        for (int k = 0; k < 20; ++k) {
          if (base[k] == -1.)
            continue;
          double level = 0., cap = 1.e40,
                 weight = k == 17   ? 2.4
                          : k == 18 ? 1.5
                          : k == 19 ? 3.
                                    : 1.;
          if (k < 12)
            cap = worst[k];
          if (k < 11 && base[k] <= secondary[k] + 1.e-12)
            cap = min(cap, secondary[k] - 1.e-7);
          if (k == 11) {
            level = .05;
            if (base[k] <= level)
              cap = min(cap, level);
            weight = .08;
          } else if (k >= 12 && k <= 16)
            weight = k == 16 ? 0. : .17;
          if (base[k] <= 1.e-11)
            cap = min(cap, -1.e-7);
          P grad{};
          for (int m = 0; m < 3; m++)
            grad[m] = (dif[t][m][k] - base[k]) / h;
          model.add(grad, base[k], cap, level, weight);
        }
        if (slide && mesh.layer[cells[t]] == 1) {
          const auto &e = mesh.h[cells[t]];
          for (int m = 0; m < 4; m++)
            if (e[m + 4] == w) {
              for (int j : {e[4 + (m + 1) % 4], e[4 + (m + 3) % 4]}) {
                if (find(around.begin(), around.end(), j) == around.end()) {
                  around.push_back(j);
                  model.edge(surface - p[j], bands[5], bands[6], 8.);
                }
              }
            }
        }
        if (mesh.layer[cells[t]])
          continue;
        const auto &e = mesh.h[cells[t]];
        for (int m = 0; m < 8; ++m)
          if (e[m] == i) {
            for (int j : {e[X[m]], e[Y[m]], e[m ^ 4]}) {
              if (find(around.begin(), around.end(), j) == around.end()) {
                around.push_back(j);
                if (!tilt)
                  model.edge(old - p[j], bands[0], bands[1]);
                else {
                  // The differential of the projected endpoint is aa^T.
                  const double edgeLength = sqrt(sq(old - p[j]));
                  P deriv = axis * (dot(axis, old - p[j]) / edgeLength);
                  model.add(deriv, edgeLength,
                            edgeLength <= bands[1] ? bands[1] : 1.e90, bands[1],
                            .2);
                  model.add(deriv * (-1.), -edgeLength,
                            edgeLength >= bands[0] ? -bands[0] : 1.e90,
                            -bands[0], .2);
                }
              }
            }
          }
      }
      model.propose([&](P d) {
        if (sq(d) < 1.e-17)
          return;
        P trial = old + d;
        if (!slide && w >= 0) {
          if (sq(trial - p[w]) < 1.e-18)
            return;
          trial = p[w] + (trial - p[w]) * (length[s] / sqrt(sq(trial - p[w])));
        }
        if (sq(trial - origin[s]) > bound * bound)
          return;
        if (slide &&
            sq(surface + (trial - old) - anchor[s]) > maxSlip * maxSlip)
          return;
        propose(trial);
        if (tilt && (sq(p[i] - origin[s]) > bound * bound ||
                     abs(sqrt(sq(p[i] - p[w])) - length[s]) > 1.e-9))
          return;
        if (scoreTrial())
          q = trial;
      });
      propose(q);
      return sq(q - old) > 1.e-22;
    }
    for (int k = 0; k < 5; ++k, step *= .38) {
      P center = q;
      for (P d : searchDirs)
        for (double sign : {-1., 1.}) {
          P trial = center + d * (sign * step);
          trial = trial - normal[i] * dot(normal[i], trial - origin[s]);
          if (w >= 0) {
            if (sq(trial - p[w]) < 1.e-22)
              continue;
            trial =
                p[w] + (trial - p[w]) * (length[s] / sqrt(sq(trial - p[w])));
          }
          if (sq(trial - origin[s]) > bound * bound)
            continue;
          put(s, trial);
          if (scoreTrial())
            q = trial;
        }
    }
    put(s, q);
    return sq(old - q) > 1.e-22;
  }
  int improve(int s, double trust) {
    if (alignColumns)
      return orient(s, trust);
    if (guarded)
      return pitch > 0. ? improvePitch(s, trust) : guardMove(s, trust);
    auto &p = mesh.p;
    int i = ids[s], w = wall[i];
    double best = score(s, -2.);
    if (best >= target)
      return 0;
    const P old = p[i];
    double bound = scale[s] * trust;
    double step = .54 * bound;
    P q = old;
    auto valid = [&]() {
      return all_of(star[s].begin(), star[s].end(), [&](int t) {
        return (!combined || scaled(mesh.h[t], mesh.p) >= cornerMargin[t]) &&
               boundOf(mesh.h[t], mesh.p) > margin[t];
      });
    };
    if (!slip[s].empty()) {
      P from = p[w], direction = old - from, selected = from;
      for (P candidate : slip[s]) {
        P relocated = candidate + direction;
        if (sq(relocated - origin[s]) > bound * bound)
          continue;
        p[w] = candidate;
        put(s, relocated);
        double value = score(s, best);
        if (value > best + 1.e-9 && valid()) {
          q = relocated;
          selected = candidate;
          best = value;
        }
      }
      p[w] = selected;
      put(s, q);
    }
    for (int level = 0; level < 6; ++level, step *= .46) {
      P center = q;
      for (P d : searchDirs)
        for (double sign : {-1., 1.}) {
          P trial = center + d * (step * sign);
          trial = trial - normal[i] * dot(normal[i], trial - origin[s]);
          if (w >= 0) {
            if (sq(trial - p[w]) < 1.e-22)
              continue;
            trial =
                p[w] + (trial - p[w]) * (length[s] / sqrt(sq(trial - p[w])));
          }
          if (sq(trial - origin[s]) > bound * bound)
            continue;
          put(s, trial);
          double value = score(s, best);
          if (value > best + 1.e-9 && valid()) {
            best = value;
            q = trial;
          }
        }
      if (best >= target)
        break;
    }
    put(s, q);
    return sq(old - q) > 1.e-22;
  }
  void run(int steps, double trust) {
    ofstream history("repair.dat");
    for (int pass = 0; pass < steps; ++pass) {
      tilt = slideWall() && pass % 2 == 0;
      int changed = 0;
      for (size_t j = 0; j < colors.size(); ++j) {
        auto &batch = colors[pass % 2 ? colors.size() - 1 - j : j];
// Same-color stars share no incident cell, including the whole BL.
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : changed)
        for (int k = 0; k < (int)batch.size(); ++k)
          changed += improve(batch[k], trust);
      }
      history << pass + 1 << " " << ids.size() << " " << changed << endl;
      if (!changed && !tilt)
        break;
    }
  }
};

#ifndef EONMESH_HEX_REPAIR_LIBRARY
int main() try {
  ifstream in("stars.bin", ios::binary);
  in.exceptions(ios::failbit | ios::badbit);
  int a[4];
  double opts[4];
  in.read(reinterpret_cast<char *>(a), sizeof(a));
  in.read(reinterpret_cast<char *>(opts), sizeof(opts));
#ifdef _OPENMP
  omp_set_num_threads(a[3]);
#endif
  Stars s;
  s.target = opts[0];
  s.maxSlip = opts[2];
  s.combined = opts[3] == 1.;
  s.alignColumns = opts[3] == 5.;
  s.each = opts[3] == 4. || s.alignColumns;
  s.guarded = opts[3] == 2. || opts[3] == 3. || s.each;
  s.pitch = opts[3] == 3. ? s.target : 0.;
  fetch(in, s.mesh.p, a[0]);
  fetch(in, s.mesh.h, a[1]);
  fetch(in, s.mesh.layer, a[1]);
  fetch(in, s.normal, a[0]);
  if (s.maxSlip > 0.)
    fetch(in, s.pinned, a[0]);
  if (opts[3] == 6. || opts[3] == 7.) {
    s.projected = opts[3] == 7.;
    s.worst[30] = -1.e100;
    in.read(reinterpret_cast<char *>(s.bands),
            (s.projected ? 7 : 5) * sizeof(double));
    s.guarded = true;
    s.each = true;
  }
  s.setup();
  s.run(a[2], opts[1]);
  ofstream out("repaired.bin", ios::binary);
  out.exceptions(ios::failbit | ios::badbit);
  out.write(reinterpret_cast<char *>(s.mesh.p.data()),
            s.mesh.p.size() * sizeof(P));
  return 0;
} catch (const exception &e) {
  cerr << e.what() << endl;
  return 1;
}
#endif
