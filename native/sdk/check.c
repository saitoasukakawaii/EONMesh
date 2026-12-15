#include "eonmesh/sdk.h"
#include <stddef.h>
#include <string.h>
int main(void) {
  double p[] = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, -1};
  int64_t t[] = {0, 1, 2, 3, 0, 2, 1, 4}, r[] = {10, 20};
  eonmesh_summary_v1 out;
  char msg[4] = "xxx";
  if (eonmesh_abi_version() != 1 ||
      eonmesh_audit_v1(p, 15, t, 8, r, 2, &out, msg, 4) ||
      out.exterior_faces != 6 || out.interface_faces != 1 ||
      out.worst_cell != 0 || out.volume != 1. / 3 || out.min_mean_ratio <= 0 ||
      msg[0])
    return 1;
  t[0] = -1;
  if (eonmesh_audit_v1(p, 15, t, 8, r, 2, &out, msg, 4) != 1 ||
      strcmp(msg, "ver") || out.exterior_faces != 6 || out.volume != 1. / 3)
    return 2;
  if (eonmesh_audit_v1(p, 14, t, 8, r, 2, &out, NULL, 0) != 1 ||
      eonmesh_audit_v1(NULL, 15, t, 8, r, 2, &out, msg, 1) != 1 || msg[0])
    return 3;
  return 0;
}
