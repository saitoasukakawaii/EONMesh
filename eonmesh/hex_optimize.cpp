// Projected Q1 relocation on an arbitrary conforming Hex8 mesh. Analytic
// derivatives are accumulated by cell, then gathered in fixed order at nodes.
#define EONMESH_HEX_LIBRARY
#include "hex_check.cpp"
#include <deque>
#include <limits>
#ifdef _OPENMP
#include <omp.h>
#endif

using Vec = vector<P>;
using Element = array<P, 8>;
constexpr double tiny = 1.e-24;

struct Objective {
  // Log of the mean-ratio distortion, inverse scaled Jacobian and a one-sided
  // penalty. Extend the barrier to a quadratic for untangling an initial mesh.
  double threshold, shape, shear, diag, angular, barrier, layerWeight, taper;
  double epsilon, volume, reference, stretch, qualityFloor, cornerMix;
  double certificate;
  // Derivative of a lower bound on the determinant throughout [0,1]^3.
  // Evaluate det(J) at the tensor midpoint grid. Reverse the exact tensor
  // interpolation, then differentiate the signed triple products at the
  // active samples. This also detects folds invisible at all eight corners.
  double interior(const Element &a, Element &g, double diameter) const {
    P u = a[1] - a[0], v = a[3] - a[0], w = a[4] - a[0];
    P uv = a[2] - a[3] - u, uw = a[5] - a[4] - u, vw = a[7] - a[4] - v;
    P uvw = a[6] - a[7] - u - uw - uv;
    double d[27];
    auto columns = [&](double x, double y, double z, P &A, P &B, P &C) {
      A = u + uv * y + uw * z + uvw * (y * z);
      B = v + uv * x + vw * z + uvw * (x * z);
      C = w + uw * x + vw * y + uvw * (x * y);
    };
    double vol, low;
    bernstein(a, d, vol, low);
    double scale = diameter * diameter;
    const double lower = certificate * scale * diameter;
    double sum = 0.;
    for (double &q : d) {
      double gap = min(0., q - lower);
      if (detWeight > 0. && gap < 0.) {
        // -log(t) + t - 1 has zero slope at t=1. Continue with a
        // quadratic below the safety cut-off to handle trial steps.
        double t = q / lower, z = max(.01, t), diff = (t - z) / z;
        sum += detWeight * (t - 1. - log(z) - diff + .5 * diff * diff);
        q = detWeight * (1. + (diff - 1.) / z) / lower;
      } else {
        q = gap / (scale * scale);
        sum += .5 * gap * q;
      }
    }
    if (sum == 0.)
      return 0.;
    for (int h : {9, 3, 1})
      for (int i = 0; i < 27; ++i)
        if (i / h % 3 == 1) {
          d[i - h] -= .5 * d[i];
          d[i + h] -= .5 * d[i];
          d[i] *= 2.;
        }
    constexpr int ix[8] = {0, 1, 1, 0, 0, 1, 1, 0},
                  iy[8] = {0, 0, 1, 1, 0, 0, 1, 1};
    for (int i = 0; i < 27; ++i)
      if (d[i] != 0.) {
        double x = .5 * (i % 3), y = .5 * ((i / 3) % 3), z = .5 * (i / 9);
        P A, B, C;
        columns(x, y, z, A, B, C);
        P da = cross(B, C) * d[i], db = cross(C, A) * d[i],
          dc = cross(A, B) * d[i];
        for (int j = 0; j < 8; ++j) {
          double l = ix[j] ? x : 1. - x, m = iy[j] ? y : 1. - y,
                 n = j >= 4 ? z : 1. - z;
          g[j] = g[j] + da * (ix[j] ? m * n : -m * n) +
                 db * (iy[j] ? l * n : -l * n) + dc * (j >= 4 ? l * m : -l * m);
        }
      }
    return sum;
  }
  double fsi, firstFrac, lastStart, focus, pitch, sizeWeight, detWeight;
  double pitchBand, sizeFocus, angleWeight;
  double minSize, maxSize, edgeWeight, includeWallEdges, relax;
  double minWall, maxWall, wallWeight;
  double defectWeight, defectTarget, boundedFocus;
  bool repairMode = false;
  bool fitColumns = false;
  // At relax=1 use the general limits with a small slack on the safe
  // side. This provides a separate preliminary pass for extreme defects.
  double aim(double strict, double general, double repair) const {
    if (repairMode)
      return repair + (general - repair) * ((defectTarget - .235) / .30);
    return strict + (general - strict) * relax;
  }
  // One-sided penalties for the fluid-domain targets. Using every diagonal
  // pair and every edge avoids a discontinuous choice of the worst pair.
  double targets(const Element &x, bool layer, Element &g) const {
    double sum = 0.;
    constexpr int opposite[4] = {6, 7, 4, 5};
    double d[4], dd[4]{}, shortest = 1.e100, longest = 0.;
    for (int i = 0; i < 4; ++i) {
      d[i] = sq(x[i] - x[opposite[i]]) + tiny;
      shortest = min(shortest, d[i]);
      longest = max(longest, d[i]);
    }
    const double ratioGoal = aim(.815, .667, .275);
    const double targetDiagonal = ratioGoal * ratioGoal;
    const double stretchGoal = aim(.515, .272, .156);
    if (shortest < longest * targetDiagonal) {
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
          if (d[i] < targetDiagonal * d[j]) {
            double r = d[i] / d[j], gap = targetDiagonal - r;
            sum += gap * gap;
            double slope = 4. * gap / d[j];
            dd[i] -= slope;
            dd[j] += slope * r;
          }
    }
    if (!layer) {
      // Stretch requires sqrt(3)*shortest_edge/longest_diagonal >= .5.
      // The tighter 0.515 leaves room for the adjacent cell's gradients.
      for (int i = 0; i < 8; ++i)
        for (int j : {X[i], Y[i], i ^ 4})
          if (j > i) {
            P edge = x[i] - x[j];
            double len = 3. * sq(edge) + tiny;
            if (len >= stretchGoal * stretchGoal * longest)
              continue;
            double de = 0.;
            for (int k = 0; k < 4; ++k)
              if (len < stretchGoal * stretchGoal * d[k]) {
                double r = sqrt(len / d[k]), gap = stretchGoal - r;
                sum += .55 * gap * gap;
                double slope = 1.1 * gap * r;
                de -= slope * 3. / len;
                dd[k] += slope / d[k];
              }
            g[i] = g[i] + edge * de;
            g[j] = g[j] - edge * de;
          }
    }
    for (int i = 0; i < 4; ++i)
      if (dd[i] != 0.) {
        int j = opposite[i];
        P dg = (x[i] - x[j]) * dd[i];
        g[i] = g[i] + dg;
        g[j] = g[j] - dg;
      }
    // Skew from the three principal axes at the element centre.
    constexpr int sign[3][8] = {{-1, 1, 1, -1, -1, 1, 1, -1},
                                {-1, -1, 1, 1, -1, -1, 1, 1},
                                {-1, -1, -1, -1, 1, 1, 1, 1}};
    P e[3]{}, ge[3]{};
    double inv[3];
    for (int i = 0; i < 3; ++i) {
      for (int k = 0; k < 8; ++k)
        e[i] = e[i] + x[k] * sign[i][k];
      inv[i] = 1. / sqrt(sq(e[i]) + tiny);
      e[i] = e[i] * inv[i];
    }
    bool active = false;
    for (int i = 0; i < 3; ++i) {
      int j = (i + 1) % 3;
      double r = dot(e[i], e[j]), gap = abs(r) - aim(.282, .48, .89);
      if (gap <= 0.)
        continue;
      active = true;
      sum += 1.6 * gap * gap;
      double slope = 3.2 * copysign(gap, r);
      ge[i] = ge[i] + (e[j] - e[i] * r) * (slope * inv[i]);
      ge[j] = ge[j] + (e[i] - e[j] * r) * (slope * inv[j]);
    }
    if (active)
      for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 8; ++k)
          g[k] = g[k] + ge[i] * sign[i][k];
    // The mixed derivatives measure taper relative to the shorter principal
    // axis.
    for (int i = 0; i < 3; ++i) {
      int j = (i + 1) % 3;
      P b{};
      for (int k = 0; k < 8; ++k)
        b = b + x[k] * (sign[i][k] * sign[j][k]);
      int h = inv[i] > inv[j] ? i : j;
      double ratio = sqrt(sq(b) + tiny) * inv[h];
      if (ratio <= aim(.18, .38, .85))
        continue;
      double gap = ratio - aim(.18, .38, .85);
      sum += .45 * gap * gap;
      double slope = .9 * gap * inv[h];
      P db = b * (slope * inv[h] / ratio);
      P du = e[h] * (-slope * ratio);
      for (int k = 0; k < 8; ++k)
        g[k] = g[k] + db * (sign[i][k] * sign[j][k]) + du * sign[h][k];
    }
    // Opposite corner normals of a quad. Bound their chord length so
    // that the cube of the cosine has a small margin above 0.95.
    for (auto &face : faces) {
      P normal[4], a[4], b[4];
      double scale[4];
      for (int i = 0; i < 4; ++i) {
        a[i] = x[face[(i + 1) % 4]] - x[face[i]];
        b[i] = x[face[(i + 3) % 4]] - x[face[i]];
        P u = cross(a[i], b[i]);
        scale[i] = 1. / sqrt(tiny + sq(u));
        normal[i] = u * scale[i];
      }
      for (int i = 0; i < 2; ++i) {
        int j = i + 2;
        double cosine = dot(normal[i], normal[j]);
        const double chord = aim(.16, .24, 1.164);
        if (cosine >= 1. - .5 * chord * chord)
          continue;
        double angle = sqrt(max(tiny, 2. * (1. - cosine)));
        double gap = angle - chord;
        sum += .11 * gap * gap;
        double slope = -.22 * gap / angle;
        for (int k : {i, j}) {
          P dn = (normal[k ^ 2] - normal[k] * cosine) * (slope * scale[k]);
          P du = cross(b[k], dn), dv = cross(dn, a[k]);
          int ia = face[(k + 1) % 4], ib = face[(k + 3) % 4], ic = face[k];
          g[ia] = g[ia] + du;
          g[ib] = g[ib] + dv;
          g[ic] = g[ic] - du - dv;
        }
      }
    }
    if (!layer) {
      // Lower bound on the shape at each corner using a smooth
      // orientation margin, avoiding a singular power at det = 0.
      for (int i = 0; i < 8; ++i) {
        int ia = X[i], ib = Y[i], ic = i ^ 4;
        P a = x[ia] - x[i], b = x[ib] - x[i], c = x[ic] - x[i];
        double tr = (sq(a) + sq(b) + sq(c)) / 3. + tiny;
        double sg = (((i % 2) ^ (i / 4)) ? -1. : 1.) / (tr * sqrt(tr));
        P bc = cross(b, c);
        double r = sg * dot(a, bc);
        if (angleWeight > 0.) {
          // Reciprocal Frobenius condition of the corner Jacobian.
          // 3 det(J)/(||J||_F ||cof(J)||_F) stays finite at zero volume.
          P ca = cross(c, a), ab = cross(a, b);
          double cols = 3. * tr, cof = sq(bc) + sq(ca) + sq(ab) + tiny;
          double scale = copysign(3. / sqrt(cols * cof), sg);
          double inv = scale * dot(a, bc);
          double gap = min(0., inv - aim(.262, .135, .127));
          if (gap < 0.) {
            const double k = angleWeight * (repairMode ? 3.5 : .45);
            sum += k * gap * gap;
            auto grad = [&](P u, P v, P w, P vw) {
              P half = u * (sq(v) + sq(w)) - v * dot(u, v) - w * dot(u, w);
              return (vw * scale -
                      (u * (1. / cols) + half * (1. / cof)) * inv) *
                     (2. * k * gap);
            };
            P da = grad(a, b, c, bc), db = grad(b, c, a, ca),
              dc = grad(c, a, b, ab);
            g[ia] = g[ia] + da;
            g[ib] = g[ib] + db;
            g[ic] = g[ic] + dc;
            g[i] = g[i] - da - db - dc;
          }
        }
        if (r >= aim(.5, .185, .058))
          continue;
        double gap = aim(.5, .185, .058) - r;
        sum += .24 * gap * gap;
        double slope = -.48 * gap;
        P da = (bc * sg - a * (r / tr)) * slope;
        P db = (cross(c, a) * sg - b * (r / tr)) * slope;
        P dc = (cross(a, b) * sg - c * (r / tr)) * slope;
        g[ia] = g[ia] + da;
        g[ib] = g[ib] + db;
        g[ic] = g[ic] + dc;
        g[i] = g[i] - da - db - dc;
      }
    }
    if (angleWeight > 0.) {
      // Use signed edge angles and a per-corner normalized triple
      // product. Derivatives are evaluated on each actual sublayer.
      for (int i = 0; i < 8; ++i) {
        const int ids[3] = {X[i], Y[i], i ^ 4};
        P u[3], du[3]{};
        double inv[3];
        for (int j = 0; j < 3; ++j) {
          P a = x[ids[j]] - x[i];
          inv[j] = 1. / sqrt(sq(a) + tiny);
          u[j] = a * inv[j];
        }
        const double sign = ((i % 2) ^ (i / 4)) ? -1. : 1.;
        double s = dot(u[0], cross(u[1], u[2])) * sign;
        double deficit = min(0., s - aim(.72, .535, .235));
        sum += .24 * angleWeight * deficit * deficit;
        for (int j = 0; j < 3; ++j) {
          int k = (j + 1) % 3;
          if (deficit < 0.) {
            P n = cross(u[k], u[(j + 2) % 3]) * sign;
            du[j] =
                du[j] + (n - u[j] * s) * (.48 * angleWeight * deficit * inv[j]);
          }
          double r = dot(u[j], u[k]), gap = abs(r) - aim(.489, .69, .944);
          if (gap > 0.) {
            sum += .32 * angleWeight * gap * gap;
            double v = .64 * angleWeight * copysign(gap, r);
            du[j] = du[j] + (u[k] - u[j] * r) * (v * inv[j]);
            du[k] = du[k] + (u[j] - u[k] * r) * (v * inv[k]);
          }
        }
        for (int j = 0; j < 3; ++j) {
          g[ids[j]] = g[ids[j]] + du[j];
          g[i] = g[i] - du[j];
        }
      }
      if (!layer) {
        P edges[12];
        int start[12], end[12], count = 0;
        double d2[12], top = 0.;
        for (int i = 0; i < 8; ++i)
          for (int j : {X[i], Y[i], i ^ 4})
            if (j > i) {
              int k = count++;
              start[k] = i;
              end[k] = j;
              edges[k] = x[i] - x[j];
              d2[k] = sq(edges[k]) + tiny;
              top = max(top, d2[k]);
            }
        const double limit = 1. / aim(2.94, 3.9, 8.5);
        for (int i = 0; i < 12; ++i)
          if (d2[i] < limit * limit * top)
            for (int j = 0; j < 12; ++j)
              if (d2[i] < limit * limit * d2[j]) {
                double r = sqrt(d2[i] / d2[j]), gap = limit - r;
                sum += .22 * angleWeight * gap * gap;
                double a = -.44 * angleWeight * gap * r;
                for (int k : {i, j}) {
                  P dg = edges[k] * ((k == i ? a : -a) / d2[k]);
                  g[start[k]] = g[start[k]] + dg;
                  g[end[k]] = g[end[k]] - dg;
                }
              }
      }
    }
    if (focus > 0.) {
      // Limit the influence of outlying cells on already smooth neighbours.
      const double s = focus * focus;
      double factor = s / (s + sum);
      // Geman-McClure loss suppresses outliers faster than the log
      // penalty. It is useful late in optimization, once the lower
      // quality tail is protected by a separate objective.
      double slope = boundedFocus > 0. ? factor * factor : factor;
      for (P &z : g)
        z = z * slope;
      sum = boundedFocus > 0. ? sum * factor : s * log1p(sum / s);
    }
    return sum;
  }
  double targetGradient(const Element &x, bool layer, Element &g) const {
    if (!layer) {
      Element grad{};
      double r = targets(x, false, grad);
      for (int i = 0; i < 8; ++i)
        g[i] = g[i] + grad[i] * fsi;
      return r * fsi;
    }
    // Two representative sublayers, at the wall and next to the core.
    // Only the endpoints are independent. Pull back both contributions.
    double sum = 0.;
    for (int j = 0; j < 2; ++j) {
      const double inner = j ? 1. : firstFrac, outer = j ? lastStart : 0.;
      Element sub{}, grad{};
      for (int k = 0; k < 4; ++k) {
        P t = x[k] - x[k + 4];
        sub[k] = x[k + 4] + t * inner;
        sub[k + 4] = x[k + 4] + t * outer;
      }
      sum += targets(sub, true, grad);
      for (int k = 0; k < 4; ++k) {
        g[k] = g[k] + (grad[k] * inner + grad[k + 4] * outer) * (.5 * fsi);
        g[k + 4] =
            g[k + 4] +
            (grad[k] * (1. - inner) + grad[k + 4] * (1. - outer)) * (.5 * fsi);
      }
    }
    return sum * (.5 * fsi);
  }
  double cell(const Element &x, bool layer, Element &g, double &worst,
              double diameter) const {
    double sum = certificate > 0. ? interior(x, g, diameter) : 0.;
    double d2 = diameter * diameter, d3 = d2 * diameter;
    for (int k = 0; k < 8; ++k) {
      const int ix = X[k], iy = Y[k], iz = k ^ 4;
      P a = x[ix] - x[k], b = x[iy] - x[k], c = x[iz] - x[k];
      const double aa = sq(a) + tiny, bb = sq(b) + tiny, cc = sq(c) + tiny;
      const double inv = (((k % 2) ^ (k / 4)) ? -1. : 1.) / sqrt(aa * bb * cc);
      P bc = cross(b, c);
      const double s = dot(a, bc) * inv;
      worst = min(worst, s);
      if (qualityFloor > 0. && (!layer || fitColumns)) {
        // Feasibility phase. Each individual orientation inequality is
        // affine in a single moved vertex. The mean-ratio margin discourages
        // slivers and the constant margin prevents collapse to zero volume.
        const double sign = inv > 0. ? 1. : -1.;
        const double det = sign * dot(a, bc);
        const double radius = sqrt((aa + bb + cc) / 3.);
        // A convex combination of the RMS-cubed and edge-product
        // margins permits controlled anisotropy without accepting collapse.
        double r = (1. - cornerMix) * qualityFloor * radius;
        double t = cornerMix * qualityFloor * sqrt(aa * bb * cc);
        double gap = volume * d3 + r * radius * radius + t - det;
        if (gap > 0.) {
          double coeff = gap / (d2 * d2);
          sum += .5 * gap * coeff;
          P da = (a * (r + t / aa) - bc * sign) * coeff;
          P db = (b * (r + t / bb) - cross(c, a) * sign) * coeff;
          P dc = (c * (r + t / cc) - cross(a, b) * sign) * coeff;
          g[ix] = g[ix] + da;
          g[iy] = g[iy] + db;
          g[iz] = g[iz] + dc;
          g[k] = g[k] - (da + db + dc);
        }
        continue;
      }
      if (epsilon > 0. && !layer) {
        // Smooth the positive part of det for initially folded elements.
        // Its logarithmic derivative is 1/hypot(det,epsilon). All quantities
        // are nondimensionalized by the reference RMS edge length.
        const double sign = inv > 0. ? 1. : -1.;
        const double det = sign * dot(a, bc) / d3;
        const double root = sqrt(det * det + epsilon * epsilon);
        const double chi = det >= 0. ? .5 * (det + root)
                                     : .5 * epsilon * epsilon / (root - det);
        const double r = 1. / cbrt(chi);
        const double coeff = r * r / (3. * d2);
        const double F = (aa + bb + cc) * coeff;
        const double G = .5 * volume * (1. + det * det) / chi;
        double excess = max(0., (aa + bb + cc) / (3. * d2) - 1.);
        sum += F + G + stretch * excess * excess;
        const double slope =
            (volume * det / chi - (2. * F / 3. + G) / root) * sign / d3;
        const double stiffness = 2. * coeff + 4. * stretch * excess / (3. * d2);
        P da = a * stiffness + bc * slope;
        P db = b * stiffness + cross(c, a) * slope;
        P dc = c * stiffness + cross(a, b) * slope;
        g[ix] = g[ix] + da;
        g[iy] = g[iy] + db;
        g[iz] = g[iz] + dc;
        g[k] = g[k] - (da + db + dc);
        continue;
      }
      const double d = max(barrier, s);
      const double t = min(0., s - threshold);
      const double z = (d - s) / d;
      sum += (1. + z + z * z) / d - 1. + shear * t * t;
      const double ds = -(1. + 2. * z) / (d * d) + 2. * shear * t;
      const double tr = aa + bb + cc;
      double m = 0., n = -ds * s;
      if (!layer && shape > 0.) {
        // Dimensionless mean-ratio term only in the isotropic core.
        sum += .5 * shape * log(tr * tr * tr / (27. * aa * bb * cc));
        m = 3. * shape / tr;
        n -= shape;
      }
      P da = bc * (inv * ds) + a * (m + n / aa);
      P db = cross(c, a) * (inv * ds) + b * (m + n / bb);
      P dc = cross(a, b) * (inv * ds) + c * (m + n / cc);
      // Cosines use each pair of real edges, not a best-fit orthogonal frame.
      if (angular > 0.) {
        auto angle = [&](P u, P v, double uu, double vv, P &gu, P &gv) {
          double prod = dot(u, v);
          double r = prod * prod / (uu * vv);
          if (r <= .16)
            return;
          double q = r - .16;
          sum += angular * q * q;
          double w = 4. * angular * q * prod / (uu * vv);
          gu = gu + (v - u * (prod / uu)) * w;
          gv = gv + (u - v * (prod / vv)) * w;
        };
        angle(a, b, aa, bb, da, db);
        angle(a, c, aa, cc, da, dc);
        angle(b, c, bb, cc, db, dc);
      }
      g[ix] = g[ix] + da;
      g[iy] = g[iy] + db;
      g[iz] = g[iz] + dc;
      g[k] = g[k] - (da + db + dc);
    }
    const bool separateWall = layer && wallWeight > 0.;
    const double ew = separateWall
                          ? wallWeight
                          : (layer && !includeWallEdges ? 0. : edgeWeight);
    if (ew > 0.) {
      const double low = separateWall ? minWall : minSize;
      const double high = separateWall ? maxWall : maxSize;
      // A dimensionless dead band on the twelve core edges. A positive
      // Jacobian alone does not keep a highly stretched edge from collapsing.
      // For a collapsed stack, only the four true outer edges are eligible.
      for (int i = layer ? 4 : 0; i < 8; ++i)
        for (int j : {X[i], Y[i], i ^ 4})
          if (j > i) {
            P edge = x[i] - x[j];
            double size = sqrt(sq(edge) + tiny);
            if (size >= low && size <= high)
              continue;
            double goal = clamp(size, low, high);
            double gap = (size - goal) / goal;
            sum += .5 * ew * gap * gap;
            P dg = edge * (ew * gap / (size * goal));
            g[i] = g[i] + dg;
            g[j] = g[j] - dg;
          }
    }
    if (diag > 0.) {
      // Penalize variance of the four squared body diagonals, scale invariant.
      double a[4], total = 0., sqsum = 0.;
      for (int i = 0; i < 4; ++i) {
        a[i] = sq(x[i] - x[((i + 2) % 4) + 4]) + tiny;
        total += a[i];
        sqsum += a[i] * a[i];
      }
      sum += diag * (4. * sqsum / (total * total) - 1.);
      for (int i = 0; i < 4; ++i) {
        int j = ((i + 2) % 4) + 4;
        P d = (x[i] - x[j]) *
              (16. * diag * (a[i] - sqsum / total) / (total * total));
        g[i] = g[i] + d;
        g[j] = g[j] - d;
      }
    }
    if (layer && taper > 0.) {
      // Difference of adjacent wall-to-core vectors scaled by the local
      // tangential length. Only the inner endpoints are movable.
      for (int k = 0; k < 4; k++) {
        const int j = (k + 1) % 4;
        P w = x[k + 4] - x[j + 4], d = (x[k] - x[j]) - w;
        const double r = taper / (sq(w) + tiny);
        sum += r * sq(d);
        g[k] = g[k] + d * (2. * r);
        g[j] = g[j] - d * (2. * r);
        P dw = (d + w * (sq(d) / (sq(w) + tiny))) * (-2. * r);
        g[k + 4] = g[k + 4] + dw;
        g[j + 4] = g[j + 4] - dw;
      }
    }
    if (layer && sizeWeight > 0.) {
      // Tangential spacing of the true outer quad, independent of BL depth.
      for (int i = 4; i < 8; ++i) {
        int j = i == 7 ? 4 : i + 1;
        P edge = x[i] - x[j];
        double r = (sq(edge) + tiny) / (pitch * pitch);
        double loss, slope;
        if (pitchBand > 0.) {
          double length = sqrt(r);
          double excess =
              length - clamp(length, 1. - pitchBand, 1. + pitchBand);
          loss = excess * excess;
          slope = 2. * excess / length;
        } else {
          loss = .5 * (r - 1. - log(r));
          slope = 1. - 1. / r;
        }
        if (sizeFocus > 0.) {
          double w = sizeFocus * sizeFocus;
          slope *= w / (w + loss);
          loss = w * log1p(loss / w);
        }
        sum += sizeWeight * loss;
        P dg = edge * (sizeWeight * slope / (pitch * pitch));
        g[i] = g[i] + dg;
        g[j] = g[j] - dg;
      }
    }
    if (fsi > 0.)
      sum += targetGradient(x, layer, g);
    if (defectWeight > 0.) {
      // Robust fitting down-weights outliers. Apply an independent,
      // non-robust penalty to badly distorted cells so that the worst
      // patches still contribute when the main objective is saturated.
      Objective repair = *this;
      repair.repairMode = true;
      repair.focus = 0.;
      repair.fsi = defectWeight;
      repair.angleWeight = max(1.6, angleWeight);
      sum += repair.targetGradient(x, layer, g);
    }
    if (layer) {
      for (P &d : g)
        d = d * layerWeight;
      sum *= layerWeight;
    }
    return sum;
  }
};

#include "hex_fit.cpp"

struct Program {
  SizingFit fit;
  vector<Hex> h;
  Vec ref, plane;
  vector<int> anchor, level, adj, row, dependent;
  vector<double> length, scale, diameter;
  vector<double> minimumAllowed, lastMinimum, safeDet;
  vector<Element> deriv;
  Objective obj;
  double target, pressure, softLower, softUpper, maxSlip;
  int n, ne;
  // anchor=-2 pins the node, -1 allows free/planar motion. A nonnegative
  // anchor selects motion on a fixed-radius sphere around a pinned wall point.
  void prepare() {
    row.assign(n + 1, 0);
    for (auto &hex : h)
      for (int v : hex) {
        if (v < 0 || v >= n)
          throw runtime_error("vertex index out of range");
        ++row[v + 1];
      }
    for (int i = 0; i < n; ++i)
      row[i + 1] += row[i];
    adj.resize(row.back());
    vector<int> pos = row;
    for (int i = 0; i < ne; ++i)
      for (int k = 0; k < 8; ++k)
        adj[pos[h[i][k]]++] = 8 * i + k;
    deriv.resize(ne);
    diameter.assign(ne, 1.);
    if (obj.epsilon > 0. || obj.qualityFloor > 0. || obj.certificate > 0.) {
      for (int i = 0; i < ne; ++i) {
        auto &t = h[i];
        double d = 0.;
        for (int k = 0; k < 8; ++k)
          for (int j : {X[k], Y[k], k ^ 4})
            if (k < j)
              d += sq(ref[t[k]] - ref[t[j]]);
        diameter[i] =
            obj.reference > 0. ? obj.reference : sqrt(max(tiny, d / 12.));
      }
    }
    if (obj.detWeight > 0.) {
      safeDet.resize(ne);
#pragma omp parallel for schedule(static)
      for (int i = 0; i < ne; ++i) {
        double d = diameter[i];
        safeDet[i] =
            min(.08 * boundOf(h[i], ref), .1 * obj.certificate * d * d * d);
      }
      if (!(*min_element(safeDet.begin(), safeDet.end()) > 0.))
        throw runtime_error(
            "determinant barrier requires a certified starting mesh");
    }
    dependent.assign(n, -1);
    length.resize(n);
    scale.resize(n);
    for (int i = 0; i < n; ++i) {
      if (anchor[i] >= n || anchor[i] < -2)
        throw runtime_error("invalid constraint");
      if (anchor[i] >= 0) {
        int w = anchor[i];
        if (anchor[w] != -2) {
          if (!(maxSlip > 0.) || softUpper > 0. || anchor[w] != -1 ||
              dependent[w] >= 0)
            throw runtime_error("invalid sliding wall anchor");
          dependent[w] = i;
        }
        length[i] = sqrt(sq(ref[i] - ref[anchor[i]]));
        if (!(length[i] > 0))
          throw runtime_error("zero layer depth");
      }
      double sn = sq(plane[i]);
      if (sn > 0.)
        plane[i] = plane[i] * (1. / sqrt(sn));
      double a = 0.;
      for (int j = row[i]; j < row[i + 1]; ++j) {
        int r = adj[j] / 8, k = adj[j] % 8;
        for (int t : {X[k], Y[k], k ^ 4})
          a += obj.qualityFloor > 0.
                   ? 1.
                   : 1. / (tiny + max(obj.epsilon > 0.
                                          ? .25 * diameter[r] * diameter[r]
                                          : 0.,
                                      sq(ref[h[r][t]] - ref[i])));
      }
      scale[i] = anchor[i] == -2 || a == 0 ? 0. : sqrt(1. / a);
    }
  }
  P tang(int i, P r) const { return r - plane[i] * dot(r, plane[i]); }
  // Minimize in variables y. x = project(ref + S y). Use the exact adjoint
  // of the sphere and plane projections. This preserves all column lengths.
  P slip(int i, const Vec &y) const {
    P s = tang(i, y[i]) * scale[i];
    return s * (maxSlip / sqrt(sq(s) + maxSlip * maxSlip));
  }
  P projected(int i, const Vec &y) const {
    if (dependent[i] >= 0)
      return ref[i] + slip(i, y);
    P v = ref[i] + tang(i, y[i]) * scale[i];
    if (anchor[i] >= 0 && softUpper == 0.) {
      P center = ref[anchor[i]], q = v - center;
      double len = sqrt(tiny + sq(q));
      double dist = length[i];
      if (target > 0.)
        dist = clamp(len, min(length[i], target), max(length[i], target));
      v = center + q * (dist / len);
      if (dependent[anchor[i]] >= 0)
        v = v + slip(anchor[i], y);
    }
    return v;
  }
  // A global step should not be limited by a single corner. Roll back only
  // the affected stars, iterating because elements may share those points.
  void protect(Vec &y, Vec &x, const Vec &previous) {
    auto violated = [&](int i) {
      return scaled(h[i], x) < minimumAllowed[i] - 1.e-11 ||
             (!safeDet.empty() && boundOf(h[i], x) < safeDet[i]);
    };
    vector<int> active;
#pragma omp parallel
    {
      vector<int> local;
#pragma omp for schedule(static)
      for (int i = 0; i < ne; ++i)
        if (violated(i))
          local.push_back(i);
#pragma omp critical
      active.insert(active.end(), local.begin(), local.end());
    }
    while (!active.empty()) {
      vector<int> around;
      auto undo = [&](int i) {
        if (y[i] == previous[i] && x[i] == projected(i, previous))
          return;
        y[i] = previous[i];
        x[i] = projected(i, previous);
        for (int k = row[i]; k < row[i + 1]; ++k)
          around.push_back(adj[k] / 8);
      };
      for (int j : active)
        for (int i : h[j]) {
          undo(i);
          if (dependent[i] >= 0)
            undo(dependent[i]);
          if (anchor[i] >= 0 && dependent[anchor[i]] >= 0)
            undo(anchor[i]);
        }
      sort(around.begin(), around.end());
      around.erase(unique(around.begin(), around.end()), around.end());
      active.clear();
      for (int j : around)
        if (violated(j))
          active.push_back(j);
    }
  }
  double evaluate(Vec &y, Vec &grad, Vec &x, double &low,
                  const Vec *previous = nullptr) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
      x[i] = projected(i, y);
    }
    if (previous)
      protect(y, x, *previous);
    double result = 0., minimum = 1.;
#pragma omp parallel for schedule(static) reduction(+:result) reduction(min:minimum)
    for (int i = 0; i < ne; ++i) {
      Element a;
      for (int k = 0; k < 8; ++k)
        a[k] = x[h[i][k]];
      Element g{};
      double sj = 1.;
      result += obj.cell(a, level[i] > 0, g, sj, diameter[i]);
      if (fit.active())
        result += fit.cell(obj, i, a, level[i] > 0, g);
      lastMinimum[i] = sj;
      minimum = min(minimum, sj);
      deriv[i] = g;
    }
    low = minimum;
#pragma omp parallel for schedule(static) reduction(+ : result)
    for (int i = 0; i < n; ++i) {
      P g{};
      if (scale[i] > 0.) {
        for (int j = row[i]; j < row[i + 1]; ++j)
          g = g + deriv[adj[j] / 8][adj[j] % 8];
        if (fit.active())
          result += SizingFit::attachment(x[i], fit.points[i].data(), g);
        if (dependent[i] >= 0) {
          // The wall and its translated core endpoint share the slip DOF.
          int k = dependent[i];
          if (fit.active())
            result += SizingFit::attachment(x[k], fit.points[k].data(), g);
          for (int j = row[k]; j < row[k + 1]; ++j)
            g = g + deriv[adj[j] / 8][adj[j] % 8];
          P q = tang(i, y[i]) * scale[i];
          double d = sq(q) + maxSlip * maxSlip;
          g = (g - q * (dot(g, q) / d)) * (maxSlip / sqrt(d));
        } else if (anchor[i] >= 0 && softUpper > 0.) {
          P r = x[i] - ref[anchor[i]];
          double d = sqrt(tiny + sq(r));
          double err = d - clamp(d, softLower, softUpper);
          result += .5 * pressure * err * err;
          g = g + r * (pressure * err / d);
        } else if (anchor[i] >= 0) {
          P r = x[i] - x[anchor[i]];
          P q = (ref[i] - ref[anchor[i]]) + tang(i, y[i]) * scale[i];
          const double dist = sqrt(tiny + sq(r)), len = sqrt(tiny + sq(q));
          double radial = 0.;
          if (target > 0.) {
            double error = target - dist;
            result += pressure * abs(error);
            if (abs(error) > 1.e-10 && abs(dist - len) < 1.e-10) {
              radial = dot(g, r) / dist - copysign(pressure, error);
              if (abs(dist - length[i]) < 1.e-10 && radial * error > 0.)
                radial = 0.;
            }
          }
          g = (g - r * (dot(g, r) / sq(r))) * (dist / len) +
              r * (radial / dist);
        }
        g = tang(i, g) * scale[i];
      }
      grad[i] = g;
    }
    return result;
  }

  static double inner(const Vec &a, const Vec &b) {
    double value = 0;
#pragma omp parallel for schedule(static) reduction(+ : value)
    for (int i = 0; i < (int)a.size(); i++)
      value += dot(a[i], b[i]);
    return value;
  }
  static void axpy(Vec &z, const Vec &a, double w) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < (int)z.size(); ++i)
      z[i] = z[i] + a[i] * w;
  }
  struct Pair {
    Vec s, y;
    double rho, alpha;
    explicit Pair(int n) : s(n), y(n), rho(0), alpha(0) {}
  };
  Vec run(int steps, double floor, bool verbose, int memory) {
    Vec y(n), grad(n), x(n), trial(n), dg(n), dir(n);
    deque<Pair> pairs;
    double factor = 1.;
    double low = 0., nextMin = 0.;
    lastMinimum.resize(ne);
    minimumAllowed.assign(ne, -1.);
    double f = evaluate(y, grad, x, low);
    if (!isfinite(f))
      throw runtime_error("invalid initial objective");
    ofstream history("history.dat");
    history.precision(17);
    auto report = [&](int i, double step) {
      history << i << " " << f << " " << low << " " << step << endl;
      if (verbose && (i < 4 || i % 10 == 0 || i == steps))
        cout << "Hex8 step " << i << " energy " << f
             << " minimum scaled Jacobian " << low << endl;
    };
    report(0, 0.);
    auto updateBounds = [&]() {
#pragma omp parallel for schedule(static)
      for (int i = 0; i < ne; ++i)
        if (lastMinimum[i] > 0.)
          minimumAllowed[i] =
              max(minimumAllowed[i], min(floor, .92 * lastMinimum[i]));
    };
    updateBounds();
    double lastStep = .2, beta = 0.;
    for (int it = 0; it < steps; ++it) {
      double norm = inner(grad, grad);
      if (norm < 1.e-22 * n)
        break;
      if (memory && !pairs.empty()) {
        // L-BFGS two-loop recursion in the preconditioned coordinates.
        dir = grad;
        for (auto it = pairs.rbegin(); it != pairs.rend(); ++it) {
          it->alpha = inner(it->s, dir) * it->rho;
          axpy(dir, it->y, -it->alpha);
        }
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i)
          dir[i] = dir[i] * factor;
        for (auto &p : pairs)
          axpy(dir, p.s, p.alpha - p.rho * inner(p.y, dir));
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i)
          dir[i] = dir[i] * (-1.);
      } else {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i)
          dir[i] = dir[i] * beta - grad[i];
      }
      double slope = inner(grad, dir);
      if (slope >= 0. ||
          (!memory && (slope > -.15 * norm || slope < -3.5 * norm))) {
        pairs.clear();
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i)
          dir[i] = grad[i] * (-1.);
        slope = -norm;
      }
// Limit the step in the local inverse-edge-norm metric. This prevents
// highly distorted corners overshooting while most of the mesh improves.
#pragma omp parallel for schedule(static)
      for (int i = 0; i < n; ++i) {
        double len = sq(dir[i]);
        if (len > 1.)
          dir[i] = dir[i] * (1. / sqrt(len));
      }
      slope = inner(grad, dir);
      if (slope >= 0.) {
        pairs.clear();
        beta = 0.;
        continue;
      }
      double alpha = memory && !pairs.empty() ? 1. : min(.6, lastStep * 1.55),
             f1 = 0.;
      bool accepted = false;
      for (int tries = 0; tries < 22; ++tries) {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i)
          trial[i] = y[i] + dir[i] * alpha;
        f1 = evaluate(trial, dg, x, nextMin,
                      floor > 0. || !safeDet.empty() ? &y : nullptr);
        if (isfinite(f1) && f1 <= f + 1.e-4 * alpha * slope) {
          accepted = true;
          break;
        }
        // Safeguarded quadratic interpolation.
        double fac = (-.5 * slope * alpha) / (f1 - f - slope * alpha);
        alpha *= isfinite(fac) && fac > 0. ? min(.5, max(.1, fac)) : .35;
      }
      if (!accepted) {
        if (beta == 0. && pairs.empty())
          break;
        pairs.clear();
        beta = 0.;
        lastStep = .05;
        continue;
      }
      if (memory) {
        if ((int)pairs.size() == memory) {
          pairs.push_back(std::move(pairs.front()));
          pairs.pop_front();
        } else
          pairs.emplace_back(n);
        Pair &p = pairs.back();
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
          p.s[i] = trial[i] - y[i];
          p.y[i] = dg[i] - grad[i];
        }
        const double sy = inner(p.s, p.y), yy = inner(p.y, p.y);
        if (sy > 1.e-18 && yy > 1.e-18) {
          p.rho = 1. / sy;
          factor = clamp(sy / yy, 1.e-12, 10.);
        } else
          pairs.pop_back();
      } else {
        double prod = inner(dg, grad);
        beta = max(0., min(2., (inner(dg, dg) - prod) / norm));
        if ((it + 1) % 20 == 0)
          beta = 0.;
      }
      y.swap(trial);
      grad.swap(dg);
      f = f1;
      low = nextMin;
      updateBounds();
      lastStep = alpha;
      report(it + 1, alpha);
      if (alpha < 1.e-10)
        break;
    }
    // The last trial may have been rejected.
    evaluate(y, grad, x, low);
    return x;
  }
};

int main() try {
  static_assert(sizeof(P) == 3 * sizeof(double) && sizeof(int) == 4,
                "packed data required");
  ifstream file("input.bin", ios::binary);
  file.exceptions(ios::badbit | ios::failbit);
  int info[6];
  double params[42];
  file.read(reinterpret_cast<char *>(info), sizeof(info));
  file.read(reinterpret_cast<char *>(params), sizeof(params));
  Program problem;
  int n = problem.n = info[0], m = problem.ne = info[1];
  if (n <= 0 || m <= 0 || m > numeric_limits<int>::max() / 8)
    throw runtime_error("invalid dimensions");
  problem.obj = {
      params[0],  params[1],  params[2],  params[3],  params[4],  params[5],
      params[7],  params[8],  params[11], params[12], params[13], params[14],
      params[15], params[26], params[16], params[19], params[20], params[21],
      params[22], params[24], params[25], params[27], params[28], params[29],
      params[30], params[31], params[32], params[33], params[34], params[35],
      params[36], params[37], params[38], params[39], params[40], params[41]};
  problem.maxSlip = params[23];
  problem.softLower = params[17];
  problem.softUpper = params[18];
  problem.target = params[9];
  problem.pressure = params[10];
#ifdef _OPENMP
  omp_set_num_threads(info[3]);
#endif
  fetch(file, problem.ref, n);
  fetch(file, problem.h, m);
  fetch(file, problem.level, m);
  fetch(file, problem.anchor, n);
  fetch(file, problem.plane, n);
  problem.fit.load(n, m);
  // A fit operates on full-depth, collapsed columns. Keep their corner
  // feasibility constraints while retaining wall-only projection terms.
  problem.obj.fitColumns = problem.fit.active();
  problem.prepare();
  Vec out = problem.run(info[2], params[6], info[4], info[5]);
  ofstream result("points.bin", ios::binary);
  result.exceptions(ios::badbit | ios::failbit);
  result.write(reinterpret_cast<char *>(out.data()), sizeof(P) * n);
  return 0;
} catch (const exception &e) {
  cerr << e.what() << endl;
  return 1;
}
