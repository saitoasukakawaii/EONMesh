// Tangent-space suggestions for the strict edge/quality search.  The small
// linearized problem only proposes steps.  The original nonlinear tests on the
// entire star, including Bernstein coefficients, decide acceptance.
struct LocalStep {
  struct Limit {
    P a;
    double b;
  };
  struct Goal {
    P a;
    double d, importance;
  };
  vector<Limit> active;
  vector<Goal> goals;
  P u{}, v{}, avg{};
  double radius;
  LocalStep(P plane, P ray, double r) : u(plane), radius(r) {
    P t = ray - u * dot(ray, u);
    if (sq(t) > 1.e-20)
      v = t * (1. / sqrt(sq(t)));
  }
  P tangent(P a) const { return a - u * dot(u, a) - v * dot(v, a); }
  void add(P grad, double here, double cap, double level, double importance) {
    P a = tangent(grad);
    double m = sqrt(sq(a));
    if (m < 1.e-10)
      return;
    a = a * (1. / m);
    double b = max(0., (cap - here) / m);
    if (b < radius * 1.03)
      active.push_back({a, b});
    double d = (here - level) / m;
    if (d > 0. && d < radius * 3. && importance > 0.) {
      goals.push_back({a, d, importance});
      avg = avg - a * (importance / (.12 + d / radius));
    }
  }
  void edge(P vec, double lo, double hi, double weight = .64) {
    double h = sqrt(sq(vec));
    if (h <= 1.e-12)
      return;
    add(vec * (1. / h), h, h <= hi ? hi : 1.e90, hi, weight);
    add(vec * (-1. / h), -h, h >= lo ? -lo : 1.e90, -lo, weight);
  }
  P clamp(P d) const {
    if (sq(d) > radius * radius)
      d = d * (radius / sqrt(sq(d)));
    return d;
  }
  template <class Visit> void propose(Visit visit) {
    if (goals.empty())
      return;
    // Cyclic half-space projections, prioritizing the nearest reachable
    // targets. Use a small interior margin for curved length constraints.
    auto cut = [&](P x, const Goal *goal) {
      for (int it = 0; it < 10; ++it) {
        double err = 0.;
        if (goal) {
          const double r = dot(x, goal->a) + goal->d * 1.024 + 1.e-5;
          if (r > 0.)
            x = x - goal->a * r;
        }
        x = clamp(x);
        for (auto &h : active) {
          double r =
              dot(x, h.a) - h.b + min(.04 * h.b + sq(x) * .46, .075 * radius);
          if (r > 1.e-10) {
            x = x - h.a * r;
            err = max(err, r);
          }
        }
        if (err < 1.e-8)
          break;
      }
      return clamp(x);
    };
    if (sq(avg) > 1.e-16) {
      P d = cut(avg * (.97 * radius / sqrt(sq(avg))), nullptr);
      for (double a : {1., .55, .19, .057})
        visit(d * a);
    }
    int count = min(9, int(goals.size()));
    partial_sort(goals.begin(), goals.begin() + count, goals.end(),
                 [](const Goal &a, const Goal &b) {
                   return a.d * b.importance < b.d * a.importance;
                 });
    for (int j = 0; j < count; j++) {
      const Goal &g = goals[j];
      P x = cut({}, &g);
      if (sq(x) < 1.e-16)
        continue;
      visit(x);
      visit(x * .53);
      if (-dot(x, g.a) > g.d * .83)
        visit(x * 1.085);
    }
  }
};
