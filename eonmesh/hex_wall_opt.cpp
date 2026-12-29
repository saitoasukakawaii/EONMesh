// Quad4 wall redistribution before the volume is swept. Projected Jacobi
// updates in the nodal tangent planes with local orientation safeguards.
#define EONMESH_HEX_LIBRARY
#include "hex_check.cpp"

namespace {
P unit(P u) { return u * (1. / sqrt(max(1.e-28, sq(u)))); }

double shape(const Quad &q, const vector<P> &p, P &normal) {
  normal = unit(cross(p[q[2]] - p[q[0]], p[q[3]] - p[q[1]]));
  double s = 1.;
  for (int i = 0; i < 4; ++i) {
    P a = p[q[(i + 1) % 4]] - p[q[i]], b = p[q[(i + 3) % 4]] - p[q[i]];
    s = min(s, dot(cross(a, b), normal) / sqrt(max(1.e-28, sq(a) * sq(b))));
  }
  return s;
}
void safeguard(const vector<Quad> &faces, const vector<P> &old,
               vector<P> &trial, vector<P> &velocity, double target) {
  vector<int> queue(faces.size());
  vector<vector<int>> star(old.size());
  vector<int> stamps(old.size(), -1);
  for (int i = 0; i < (int)faces.size(); ++i) {
    queue[i] = i;
    for (int j : faces[i])
      star[j].push_back(i);
  }
  int round = 0;
  while (!queue.empty()) {
    vector<int> bad;
    for (int i : queue) {
      P n0, n1;
      double s0 = shape(faces[i], old, n0);
      double s1 = shape(faces[i], trial, n1);
      if (s1 + 1.e-10 >= min(target, s0 * 0.991) && dot(n0, n1) > .87)
        continue;
      for (int j : faces[i])
        if (stamps[j] != round && trial[j] != old[j]) {
          stamps[j] = round;
          bad.push_back(j);
        }
    }
    queue.clear();
    for (int j : bad) {
      velocity[j] = {};
      trial[j] = round >= 9 ? old[j] : (trial[j] + old[j]) * .5;
      queue.insert(queue.end(), star[j].begin(), star[j].end());
    }
    sort(queue.begin(), queue.end());
    queue.erase(unique(queue.begin(), queue.end()), queue.end());
    ++round;
  }
}
} // namespace

int main() try {
  ifstream in("quad.bin", ios::binary);
  in.exceptions(ios::failbit | ios::badbit);
  int info[3];
  double args[3];
  in.read(reinterpret_cast<char *>(info), sizeof(info));
  in.read(reinterpret_cast<char *>(args), sizeof(args));
  int n = info[0], m = info[1], steps = info[2];
  double h = args[0], strength = args[1], target = args[2];
  vector<P> x, ref, normal, momentum;
  vector<double> weight;
  vector<Quad> faces;
  fetch(in, ref, n);
  fetch(in, faces, m);
  fetch(in, x, n);
  fetch(in, momentum, n);
  fetch(in, weight, n);
  for (auto &q : faces)
    for (int idx : q)
      if (idx < 0 || idx >= n)
        throw runtime_error("invalid quad node");
  vector<P> g(n);
  vector<double> diag(n);
  normal.assign(n, P{});
  for (auto &q : faces) {
    P t = unit(cross(ref[q[2]] - ref[q[0]], ref[q[3]] - ref[q[1]]));
    for (int i : q)
      normal[i] = normal[i] + t;
  }
  for (P &u : normal)
    u = unit(u);
  for (int k = 0; k < steps; ++k) {
    fill(g.begin(), g.end(), P{});
    fill(diag.begin(), diag.end(), 0.);
    for (auto &q : faces) {
      P local = unit(cross(x[q[2]] - x[q[0]], x[q[3]] - x[q[1]]));
      for (int j = 0; j < 4; ++j) {
        const int i = q[j], u = q[(j + 1) % 4], v = q[(j + 3) % 4];
        P a = x[u] - x[i], b = x[v] - x[i];
        double aa = sq(a) + 1.e-20, bb = sq(b) + 1.e-20;
        double ab = sqrt(aa * bb);
        double sine = dot(cross(a, b), local) / ab;
        double r = max(.2, sine);
        // Inverse sine, plus an isotropic distortion and a wall size term.
        double shape = .36 * (aa + bb) / ab + .28;
        double inv = (1. + (r - sine) / r) / r;
        double slope = shape / (r * r);
        double difference = .36 * (aa - bb) / ab * inv;
        double stiff = (inv * inv * shape + 1.) * (1. / aa + 1. / bb) +
                       2. * strength / (h * h);
        double du = (slope * sine + difference) / aa +
                    strength * (1. / (h * h) - 1. / aa);
        double dv = (slope * sine - difference) / bb +
                    strength * (1. / (h * h) - 1. / bb);
        P da = a * du - cross(b, local) * (slope / ab);
        P db = b * dv - cross(local, a) * (slope / ab);
        g[i] = g[i] - da - db;
        g[u] = g[u] + da;
        g[v] = g[v] + db;
        diag[i] += stiff;
        diag[u] += .5 * stiff;
        diag[v] += .5 * stiff;
      }
    }
    for (int i = 0; i < n; ++i)
      if (weight[i] > 0.) {
        P d = momentum[i] * .83 - g[i] * (.79 / max(1.e-20, diag[i]));
        d = d - normal[i] * dot(d, normal[i]);
        d = d * (weight[i] * min(1., .035 * h / sqrt(sq(d) + 1.e-22)));
        momentum[i] = d;
        x[i] = x[i] + d;
      }
  }
  safeguard(faces, ref, x, momentum, target);
  ofstream out("quadpoints.bin", ios::binary);
  out.exceptions(ios::failbit | ios::badbit);
  for (auto data : {&x, &momentum})
    out.write(reinterpret_cast<char *>(data->data()), sizeof(P) * n);
  return 0;
} catch (const exception &e) {
  cerr << e.what() << endl;
  return 1;
}
