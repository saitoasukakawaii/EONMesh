#pragma once
#include <cstddef>
#include <exception>
#include <limits>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace eonmesh {
inline int max_threads() {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}
namespace detail {
// Each iteration writes its own slot. Rethrow the lowest failing index after
// the implicit barrier, never unwind through the OpenMP runtime.
template <class F> void indexed(size_t n, F fn) {
  size_t failed = n;
  std::exception_ptr error;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 2048 && !omp_in_parallel())
#endif
  for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
    try {
      fn(size_t(i));
    } catch (...) {
#ifdef _OPENMP
#pragma omp critical(eonmesh_first_error)
#endif
      {
        if (size_t(i) < failed) {
          failed = i;
          error = std::current_exception();
        }
      }
    }
  }
  if (error)
    std::rethrow_exception(error);
}
} // namespace detail
} // namespace eonmesh
