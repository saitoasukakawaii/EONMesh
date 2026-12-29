// Element-local Q1 kernels. The columns of J are physical derivatives
// with respect to coordinates in [0,1]^3. W is a target, not a metric.
#define EONMESH_HEX_LIBRARY
#include "hex_check.cpp"
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

using Mat = array<P, 3>;
using Local = array<P, 8>;

namespace {
// Row-major inverse target on input. Matrix products use columns.
inline P right(const Mat &a, P x) {
  return a[0] * x[0] + a[1] * x[1] + a[2] * x[2];
}
inline Mat cofactor(const Mat &a) {
  return {cross(a[1], a[2]), cross(a[2], a[0]), cross(a[0], a[1])};
}
inline double frob2(const Mat &a) { return sq(a[0]) + sq(a[1]) + sq(a[2]); }

struct Law {
  int method;
  double weight;
  // Return W(F) and the first Piola derivative. Positive determinants
  // have already been checked throughout the reference element.
  double density(const Mat &F, Mat &G) const {
    const Mat C = cofactor(F);
    const double d = dot(F[0], C[0]);
    if (!(d > 0.))
      return INFINITY;
    const double i1 = frob2(F);
    double energy, a, b;
    if (method == 0) {
      // TMOP 303 + weight * 316: normalized shape and symmetric size.
      const double h = 1. / cbrt(d * d);
      energy = i1 * h / 3. - 1. + .5 * weight * (d - 1.) * (d - 1.) / d;
      a = 2. * h / 3.;
      b = -a * i1 / (3. * d) + .5 * weight * (1. - 1. / (d * d));
    } else if (method == 1) {
      // Compressible neo-Hookean, normalized by shear modulus.
      double l = log(d);
      energy = .5 * (i1 - 3.) - l + .5 * weight * l * l;
      a = 1.;
      b = (weight * l - 1.) / d;
    } else {
      // 3D Winslow: integral of inverse Dirichlet energy,
      // optionally regularized by a logarithmic volume barrier.
      double i2 = frob2(C);
      energy = .5 * (i2 / d - 3. - weight * log(d));
      b = -.5 * (i2 / (d * d) + weight / d);
      for (int i = 0; i < 3; ++i) {
        P u = F[i] * i1;
        for (int k = 0; k < 3; ++k)
          u = u - F[k] * dot(F[k], F[i]);
        G[i] = u * (1. / d) + C[i] * b;
      }
      return energy;
    }
    for (int i = 0; i < 3; ++i)
      G[i] = F[i] * a + C[i] * b;
    return energy;
  }
};
inline Local shape_derivative(double x, double y, double z) {
  Local d;
  for (int i = 0; i < 8; ++i) {
    bool r = (i % 4 == 1 || i % 4 == 2), s = (i % 4 >= 2), t = (i >= 4);
    double a = r ? x : 1. - x, b = s ? y : 1. - y, c = t ? z : 1. - z;
    d[i] = {(r ? 1. : -1.) * b * c, (s ? 1. : -1.) * a * c,
            (t ? 1. : -1.) * a * b};
  }
  return d;
}
struct Rule {
  array<Local, 8> D;
  Rule() {
    double u = .5 - .5 / sqrt(3.);
    for (int q = 0; q < 8; ++q)
      D[q] = shape_derivative(q & 1 ? 1. - u : u, q & 2 ? 1. - u : u,
                              q & 4 ? 1. - u : u);
  }
};
const Rule gauss;
inline double element(const Local &x, const double *inv, const Law &law,
                      Local &g) {
  const Mat T = {P{inv[0], inv[1], inv[2]}, P{inv[3], inv[4], inv[5]},
                 P{inv[6], inv[7], inv[8]}};
  double energy = 0.;
  for (const Local &d : gauss.D) {
    Mat J = {}, F, G;
    for (int j = 1; j < 8; ++j)
      for (int k = 0; k < 3; ++k)
        J[k] = J[k] + (x[j] - x[0]) * d[j][k];
    for (int k = 0; k < 3; ++k)
      F[k] = J[0] * T[0][k] + J[1] * T[1][k] + J[2] * T[2][k];
    double term = law.density(F, G);
    if (!isfinite(term))
      return INFINITY;
    energy += term;
    Mat dJ;
    for (int k = 0; k < 3; ++k)
      dJ[k] = right(G, T[k]);
    for (int j = 0; j < 8; ++j)
      g[j] = g[j] + right(dJ, d[j]);
  }
  double volume = inv[9] / 8.;
  for (P &a : g)
    a = a * volume;
  return energy * volume;
}
} // namespace

// Compute native quality fields for arbitrary cells without requiring a
// closed layered bundle. The Python entry point range-checks all indices.
API void q1_audit(int n, const double *x, const int *cells, int threads,
                  double *out) {
#pragma omp parallel for num_threads(threads) schedule(static) if (n > 512)
  for (int i = 0; i < n; i++) {
    Local q;
    for (int j = 0; j < 8; j++)
      copy_n(x + 3LL * cells[i * 8LL + j], 3, q[j].begin());
    double sj = 1., lo = INFINITY, hi = 0.;
    for (int j = 0; j < 8; j++) {
      P u = q[X[j]] - q[j], v = q[Y[j]] - q[j], w = q[j ^ 4] - q[j];
      const double a = sq(u), b = sq(v), c = sq(w);
      double sign = ((j % 2) ^ (j / 4)) ? -1. : 1.;
      sj = min(sj, sign * dot(u, cross(v, w)) / sqrt(max(1.e-100, a * b * c)));
      lo = min(lo, min(a, min(b, c)));
      hi = max(hi, max(a, max(b, c)));
    }
    double det[27], volume, low, lower = bernstein(q, det, volume, low);
    double *o = out + i * 5LL;
    o[0] = sj;
    o[1] = volume;
    o[2] = sqrt(hi / max(1.e-100, lo));
    o[3] = low;
    o[4] = lower;
  }
}

// Fixed order scatter: independent of the OpenMP team and bounded in RAM.
API int q1_energy(int n, int threads, int method, double weight,
                  const double *x, const int *cells, const double *targets,
                  int stride, const double *floor, double *energies,
                  double *grad, double *bounds) {
  const Law law{method, weight};
  const int block = 16384;
  vector<Local> local;
  try {
    local.resize(min(n, block));
  } catch (...) {
    return -1;
  }
  for (int start = 0; start < n;) {
    int len = min(n - start, block);
    int bad = 0;
#pragma omp parallel for num_threads(threads) schedule(static) reduction(+:bad) if(len>512)
    for (int t = 0; t < len; ++t) {
      const int i = start + t;
      Local q;
      for (int j = 0; j < 8; j++)
        copy_n(x + 3LL * cells[i * 8LL + j], 3, q[j].begin());
      double det[27], volume, low;
      bounds[i] = bernstein(q, det, volume, low);
      local[t] = {};
      energies[i] =
          bounds[i] > floor[i]
              ? element(q, targets + i * (long long)stride, law, local[t])
              : INFINITY;
      if (!isfinite(energies[i]))
        ++bad;
    }
    if (bad)
      return 1;
    for (int t = 0; t < len; ++t)
      for (int j = 0; j < 8; ++j) {
        double *g = grad + 3LL * cells[(start + t) * 8LL + j];
        for (int k = 0; k < 3; ++k)
          g[k] += local[t][j][k];
      }
    start += len;
  }
  return 0;
}

// Deterministic disjoint aggregates on a scalar Dirichlet graph. Never
// coarsen across a wall gap just because two vertices are spatially close.
API int q1_aggregate(int n, const int *row, const int *col, const double *val,
                     int *labels) {
  fill_n(labels, n, -1);
  int groups = 0;
  for (int i = 0; i < n; ++i) {
    if (labels[i] >= 0)
      continue;
    int open = 0, other = -1;
    double strongest = 0., neighbor = 0.;
    for (int j = row[i]; j < row[i + 1]; ++j) {
      int k = col[j];
      if (k == i || val[j] >= 0.)
        continue;
      if (labels[k] < 0) {
        ++open;
        strongest = max(strongest, -val[j]);
      } else if (-val[j] > neighbor) {
        neighbor = -val[j];
        other = labels[k];
      }
    }
    if (!open && other >= 0) {
      labels[i] = other;
      continue;
    }
    int group = groups++;
    labels[i] = group;
    int size = 1;
    for (int j = row[i]; j < row[i + 1] && size < 8; ++j) {
      int k = col[j];
      if (labels[k] < 0 && val[j] < 0. && -val[j] >= .1 * strongest) {
        labels[k] = group;
        ++size;
      }
    }
  }
  return groups;
}
