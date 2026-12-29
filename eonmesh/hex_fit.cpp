// Optional sizing and surface correspondences for an assembled Q1 mesh.
// Included after Objective so the standard quality derivatives are shared.
struct SizingFit {
  using Landmark =
      array<double, 12>; // weights[4], point, normal, point and plane stiffness
  vector<array<double, 8>> points;
  vector<array<double, 3>> quality;
  vector<Landmark> constraints;
  vector<int> offset;
  double lo, hi, tangLo, tangHi, cosine, coreWeight, wallWeight, normalWeight,
      soft, meanWeight, edgeWeight, focus, minimumSJ, minimumNormalDot,
      maximumEdgeDot, guardWeight, guardMin, guardMax, edgeBarrier;

  void load(int n, int m) {
    ifstream f("fit.bin", ios::binary);
    if (!f)
      return;
    f.exceptions(ios::badbit | ios::failbit);
    int header[4];
    f.read(reinterpret_cast<char *>(header), sizeof(header));
    if (header[0] != 4 || header[1] != n || header[2] != m || header[3] < 0)
      throw runtime_error("invalid sizing constraints");
    double p[19];
    f.read(reinterpret_cast<char *>(p), sizeof(p));
    lo = p[0];
    hi = p[1];
    tangLo = p[2];
    tangHi = p[3];
    cosine = p[4];
    coreWeight = p[5];
    wallWeight = p[6];
    normalWeight = p[7];
    soft = p[8];
    meanWeight = p[9];
    edgeWeight = p[10];
    focus = p[11];
    minimumSJ = p[12];
    minimumNormalDot = cbrt(p[13]);
    maximumEdgeDot = cos(p[14] * acos(-1.) / 180.);
    guardWeight = p[15];
    guardMin = p[16] * p[16];
    guardMax = p[17] * p[17];
    edgeBarrier = p[18];
    fetch(f, points, n);
    fetch(f, quality, m);
    fetch(f, offset, m + 1);
    fetch(f, constraints, header[3]);
    if (offset.front() != 0 || offset.back() != header[3] ||
        !is_sorted(offset.begin(), offset.end()))
      throw runtime_error("invalid cell landmark index");
  }
  bool active() const { return !quality.empty(); }
  static double attachment(P x, const double *target, P &g) {
    const P delta = x - P{target[0], target[1], target[2]};
    const P n{target[3], target[4], target[5]};
    double d = dot(n, delta);
    g = g + delta * target[6] + n * (d * target[7]);
    return .5 * (target[6] * sq(delta) + target[7] * d * d);
  }
  // The shape derivative of volume is the reference face integral
  // of N_i times the unnormalized physical normal. A bilinear face
  // has an affine normal, giving exact 1/3 and 2/3 moments.
  static double volume(const Element &x, Element &gv) {
    for (auto &f : faces) {
      P u = x[f[1]] - x[f[0]], v = x[f[3]] - x[f[0]],
        uv = x[f[2]] - x[f[3]] - u;
      P a = cross(u, v), b = cross(u, uv) * (1. / 3.),
        c = cross(uv, v) * (1. / 3.);
      P base = (a + b + c) * .25;
      gv[f[0]] = gv[f[0]] + base;
      gv[f[1]] = gv[f[1]] + base + b * .25;
      gv[f[2]] = gv[f[2]] + base + (b + c) * .25;
      gv[f[3]] = gv[f[3]] + base + c * .25;
    }
    double vol = 0.;
    for (int k = 1; k < 8; ++k)
      vol += dot(gv[k], x[k] - x[0]);
    return vol / 3.;
  }
  double cost(double d, double k, double &grad) const {
    if (focus > 0.) {
      double s = focus * focus, t = d * d / s;
      grad = k * d / (1. + t);
      return .5 * k * s * log1p(t);
    }
    if (soft <= 0.) {
      grad = k * d;
      return grad * d * .5;
    }
    const double r = sqrt(1. + d * d / (soft * soft));
    grad = k * d / r;
    return k * d * d / (r + 1.);
  }
  // Independent, non-saturating penalties for outliers. In a collapsed
  // column the side faces run across its full depth. Final checks still
  // use all actual sublayers and their individual face normals.
  double shapeLimits(const Element &x, Element &g) const {
    double loss = 0.;
    for (int i = 0; i < 8; i++) {
      const int q[3] = {X[i], Y[i], i ^ 4};
      P e[3];
      double r[3];
      for (int k = 0; k < 3; k++) {
        const P a = x[q[k]] - x[i];
        r[k] = 1. / sqrt(sq(a) + tiny);
        e[k] = a * r[k];
      }
      const double sign = ((i % 2) ^ (i / 4)) ? -1. : 1.;
      const double sj = sign * dot(e[0], cross(e[1], e[2]));
      const double gap = min(sj - minimumSJ, 0.);
      loss += .5 * guardWeight * gap * gap;
      P grad[3]{};
      for (int k = 0; k < 3; k++) {
        int b = (k + 1) % 3, c = (k + 2) % 3;
        if (gap < 0.)
          grad[k] = grad[k] + cross(e[b], e[c]) * (sign * guardWeight * gap);
        double a = dot(e[k], e[b]);
        double angle = a - clamp(a, -maximumEdgeDot, maximumEdgeDot);
        if (angle != 0.) {
          loss += .5 * guardWeight * angle * angle;
          grad[k] = grad[k] + e[b] * (guardWeight * angle);
          grad[b] = grad[b] + e[k] * (guardWeight * angle);
        }
      }
      for (int k = 0; k < 3; k++) {
        P f = (grad[k] - e[k] * dot(grad[k], e[k])) * r[k];
        g[q[k]] = g[q[k]] + f;
        g[i] = g[i] - f;
      }
    }
    for (const auto &face : faces) {
      P a[4], b[4], n[4];
      double inv[4];
      for (int j = 0; j < 4; j++) {
        a[j] = x[face[(j + 1) % 4]] - x[face[j]];
        b[j] = x[face[(j + 3) % 4]] - x[face[j]];
        P z = cross(a[j], b[j]);
        inv[j] = 1. / sqrt(sq(z) + tiny);
        n[j] = z * inv[j];
      }
      for (int j = 0; j < 2; j++) {
        double cosine = dot(n[j], n[j + 2]), gap = cosine - minimumNormalDot;
        if (gap >= 0.)
          continue;
        loss += .5 * guardWeight * gap * gap;
        for (int k : {j, j + 2}) {
          P dn = (n[k ^ 2] - n[k] * cosine) * (guardWeight * gap * inv[k]);
          P u = cross(b[k], dn), v = cross(dn, a[k]);
          int p = face[(k + 1) % 4], r = face[(k + 3) % 4];
          g[p] = g[p] + u;
          g[r] = g[r] + v;
          g[face[k]] = g[face[k]] - u - v;
        }
      }
    }
    return loss;
  }
  double cell(const Objective &obj, int i, const Element &x, bool layer,
              Element &g) const {
    double loss = 0.;
    const auto weights = quality[i];
    if (guardWeight > 0.)
      loss += shapeLimits(x, g);
    // Angle-based quality does not exclude an arbitrarily short edge.
    // Outside a physical dead band use z - 1 - log(z), z=(l/goal)^2.
    if (edgeBarrier > 0.) {
      for (int a = 0; a < 8; a++)
        for (int b : {X[a], Y[a], a ^ 4})
          if (b > a) {
            P e = x[a] - x[b];
            double length2 = sq(e) + tiny;
            if (length2 >= guardMin && length2 <= guardMax)
              continue;
            double goal = clamp(length2, guardMin, guardMax),
                   z = length2 / goal;
            loss += .5 * edgeBarrier * (z - 1. - log(z));
            P dl = e * (edgeBarrier * (1. / goal - 1. / length2));
            g[a] = g[a] + dl;
            g[b] = g[b] - dl;
          }
    }
    if (weights[0] > 0.) {
      Objective goal = obj;
      goal.fsi = weights[0];
      loss += goal.targetGradient(x, layer, g);
    }
    if (weights[1] > 0.) {
      Objective bound = obj;
      bound.relax = 1.;
      bound.focus = 0.;
      bound.fsi = weights[1];
      loss += bound.targetGradient(x, layer, g);
    }
    if (!layer) {
      if ((meanWeight > 0. || edgeWeight > 0.) && weights[2] > 0.) {
        struct Edge {
          int a, b;
          double length;
        };
        Edge edges[12];
        int count = 0;
        double mean = 0.;
        for (int a = 0; a < 8; ++a)
          for (int b : {X[a], Y[a], a ^ 4})
            if (b > a) {
              const double len = sqrt(sq(x[b] - x[a]) + tiny);
              edges[count++] = {a, b, len};
              mean += len / 12.;
            }
        double dm;
        loss += cost(mean - clamp(mean, lo, hi), meanWeight * weights[2], dm);
        for (auto &e : edges) {
          double dl;
          loss += cost(e.length - clamp(e.length, lo, hi),
                       edgeWeight * weights[2] / 12., dl);
          P f = (x[e.a] - x[e.b]) * ((dm / 12. + dl) / e.length);
          g[e.a] = g[e.a] + f;
          g[e.b] = g[e.b] - f;
        }
      }
      if (coreWeight > 0. && weights[2] > 0.) {
        Element gv{};
        double v = volume(x, gv), floor = lo * .25;
        double h = cbrt(max(v, floor * floor * floor)),
               scale = 1. / (3. * h * h);
        if (h <= floor)
          h = floor + (v - floor * floor * floor) * scale;
        double gap = h - clamp(h, lo, hi);
        if (gap != 0.) {
          double r;
          loss += cost(gap, coreWeight * weights[2], r);
          for (int k = 0; k < 8; ++k)
            g[k] = g[k] + gv[k] * (r * scale);
        }
      }
      return loss;
    }
    for (int k = 4; k < 8; ++k) {
      int j = k == 7 ? 4 : k + 1;
      P e = x[k] - x[j];
      double length = sqrt(sq(e) + tiny),
             gap = length - clamp(length, tangLo, tangHi);
      if (gap == 0.)
        continue;
      double r;
      loss += cost(gap, wallWeight * weights[2], r);
      P b = e * (r / length);
      g[k] = g[k] + b;
      g[j] = g[j] - b;
    }
    if (normalWeight > 0.) {
      // Compare face-centre first-cell normal projection with the
      // prescribed straight-column edge, allowing nonuniform depths.
      P u = x[6] - x[4], v = x[7] - x[5], a = cross(u, v), mean{};
      double inv = 1. / sqrt(sq(a) + tiny);
      P n = a * inv, e[4];
      double h[4];
      for (int k = 0; k < 4; ++k) {
        P d = x[k + 4] - x[k];
        h[k] = 1. / sqrt(sq(d) + tiny);
        e[k] = d * h[k];
        mean = mean + e[k] * .25;
      }
      double c = dot(n, mean), delta = min(c - cosine, 0.);
      if (delta < 0.) {
        double r = delta * normalWeight;
        loss += .5 * r * delta;
        P dn = (mean - n * c) * (r * inv), du = cross(v, dn), dv = cross(dn, u);
        g[6] = g[6] + du;
        g[4] = g[4] - du;
        g[7] = g[7] + dv;
        g[5] = g[5] - dv;
        for (int k = 0; k < 4; ++k) {
          P b = (n - e[k] * dot(n, e[k])) * (r * .25 * h[k]);
          g[k + 4] = g[k + 4] + b;
          g[k] = g[k] - b;
        }
      }
    }
    for (int j = offset[i]; j < offset[i + 1]; ++j) {
      const auto &l = constraints[j];
      P p{}, b{};
      for (int k = 0; k < 4; ++k)
        p = p + x[k + 4] * l[k];
      loss += attachment(p, l.data() + 4, b);
      for (int k = 0; k < 4; ++k)
        g[k + 4] = g[k + 4] + b * l[k];
    }
    return loss;
  }
};
