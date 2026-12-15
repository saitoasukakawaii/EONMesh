#include "eonmesh/sdk.h"
#include "eonmesh/core.hpp"
#include <cstring>
#include <numeric>
using namespace eonmesh;
uint32_t EONMESH_CALL eonmesh_abi_version(void) { return EONMESH_ABI_V1; }
int32_t EONMESH_CALL eonmesh_audit_v1(const double *xyz, Id nx, const Id *cells,
                                      Id nc, const Id *regions, Id count,
                                      eonmesh_summary_v1 *out, char *error,
                                      uint32_t capacity) {
  auto message = [&](const char *s) {
    if (error && capacity) {
      auto n = std::min<size_t>(std::strlen(s), capacity - 1);
      std::memcpy(error, s, n);
      error[n] = 0;
    }
  };
  message("");
  try {
    require(xyz && cells && regions && out && nx > 0 && nx % 3 == 0 && nc > 0 &&
                nc % 4 == 0 && count == nc / 4 &&
                uint64_t(nx) <= PTRDIFF_MAX / sizeof(double) &&
                uint64_t(nc) <= PTRDIFF_MAX / sizeof(Id),
            "invalid buffers or lengths");
    Mesh m;
    m.points.resize(nx / 3);
    m.cells.resize(count);
    for (Id i = 0; i < nx / 3; ++i)
      std::copy_n(xyz + 3 * i, 3, m.points[i].begin());
    for (Id i = 0; i < count; ++i)
      std::copy_n(cells + 4 * i, 4, m.cells[i].begin());
    m.regions.assign(regions, regions + count);
    auto a = analyze(m);
    Id exterior = std::count(a.neighbors.begin(), a.neighbors.end(), -1);
    auto worst = std::min_element(a.ratios.begin(), a.ratios.end());
    double volume = std::accumulate(a.volumes.begin(), a.volumes.end(), 0.);
    require(std::isfinite(volume), "total volume overflow");
    *out = {exterior, Id(a.faces.size()) - exterior,
            Id(worst - a.ratios.begin()), volume, *worst};
    return 0;
  } catch (const std::invalid_argument &e) {
    message(e.what());
    return 1;
  } catch (...) {
    message("mesh audit failed");
    return 2;
  }
}
