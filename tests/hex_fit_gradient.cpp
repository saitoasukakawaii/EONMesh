#include <cmath>
#include <cstdio>
#include <stdexcept>
#define main opt_main
#include "hex_optimize.cpp"
#undef main
int main() {
  SizingFit ft{};
  ft.lo = .8;
  ft.hi = .95;
  ft.tangLo = .51;
  ft.tangHi = .79;
  ft.cosine = .997;
  ft.coreWeight = 123;
  ft.wallWeight = 88;
  ft.normalWeight = 145;
  ft.meanWeight = 92;
  ft.edgeWeight = 125;
  ft.minimumSJ = .988;
  ft.minimumNormalDot = .99995;
  ft.maximumEdgeDot = .078;
  ft.guardWeight = 135.;
  ft.guardMin = 1.01 * 1.01;
  ft.guardMax = 1.13 * 1.13;
  ft.edgeBarrier = 185.;
  ft.soft = .1;
  ft.quality.push_back({0., 0., 1.});
  ft.constraints.push_back(
      {.2, .3, .1, .4, .12, .03, .5, 0., 1., 0., 42., 68.});
  ft.offset = {0, 1};
  Element x{P{0., 0., 0.},      P{1., 0., 0.},     P{1., 1., 0.},
            P{0., 1., 0.},      P{.19, .12, 1.14}, P{1.16, .13, 1.17},
            P{1.15, 1.1, 1.21}, P{.22, 1.13, 1.11}};
  Element dv{};
  double q[27], vol, low;
  bernstein(x, q, vol, low);
  if (abs(ft.volume(x, dv) - vol) > 1.e-12)
    return 2;
  for (double focus : {0., .025}) {
    ft.focus = focus;
    for (bool layer : {false, true}) {
      const auto value = [&](const Element &x, Element &g) {
        return ft.cell(Objective{}, 0, x, layer, g);
      };
      Element g{};
      double loss = value(x, g);
      if (!std::isfinite(loss) || loss <= 0.)
        return 3;
      for (int i = 0; i < 8; i++)
        for (int j = 0; j < 3; j++) {
          double h = 1.e-6;
          Element pos = x, neg = x, dummy{};
          pos[i][j] += h;
          neg[i][j] -= h;
          double fd = (value(pos, dummy) - value(neg, dummy)) / (2. * h);
          if (abs(fd - g[i][j]) > 1.e-6)
            return 4;
        }
    }
  }
  return 0;
}
