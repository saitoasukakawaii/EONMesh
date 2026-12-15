#ifndef EONMESH_SDK_H
#define EONMESH_SDK_H
#include <stdint.h>
#if defined(_WIN32)
#ifdef EONMESH_BUILD_DLL
#define EONMESH_API __declspec(dllexport)
#else
#define EONMESH_API __declspec(dllimport)
#endif
#define EONMESH_CALL __cdecl
#else
#define EONMESH_API __attribute__((visibility("default")))
#define EONMESH_CALL
#endif
#ifdef __cplusplus
extern "C" {
#endif
#define EONMESH_ABI_V1 1u
typedef struct {
  int64_t exterior_faces, interface_faces, worst_cell;
  double volume, min_mean_ratio;
} eonmesh_summary_v1;
EONMESH_API uint32_t EONMESH_CALL eonmesh_abi_version(void);
// Lengths count scalar entries. XYZ triples and zero-based Tet4 tuples are
// contiguous. Caller owns all buffers. On error only the optional
// NUL-terminated error buffer is written. Status 0 success, 1 invalid input, 2
// runtime failure.
EONMESH_API int32_t EONMESH_CALL eonmesh_audit_v1(
    const double *xyz, int64_t xyz_size, const int64_t *cells,
    int64_t cells_size, const int64_t *regions, int64_t region_count,
    eonmesh_summary_v1 *out, char *error, uint32_t capacity);
#ifdef __cplusplus
}
#endif
#endif
