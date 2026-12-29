# MESH-21/22: surface resolution and smooth centerline tensors

Surface geometry recipes may include
`"surface_size":{"min_size":0.2,"max_size":0.8,"angle_deg":20,"gradation":0.5}`.
Lengths are recipe units. The edge normal angle divided by adjacent
centroid distance is a discrete curvature proxy; target size is
angle tolerance divided by that proxy, clamped to the requested range.
Tag seams use the minimum size. A graph shortest-path envelope limits
size gradients. Every marked edge is bisected consistently on both
triangles; no moving original vertices, label inference, or smoothing the
actual lumen. This preserves the piecewise-linear surface, not the unknown
smooth patient anatomy. For nonadjacent opposing walls, enable the optional
[centroid or projected-footprint proximity sampling](surface-gap.md).
The sampled gap controls surface edge length. It does not compute an
exact medial axis or certify through-thickness volume resolution.

For centerline-aligned MMG, `metric_radius` (recipe units) selects
all-edge normalized Gaussian SPD tensor averaging instead of nearest-k
membership. The exponent is shifted by the nearest distance for stability;
the resulting tensor is smooth where finite. Positive tensors remain
positive under convex averaging. A work limit prevents uncontrolled
N-by-E evaluation, and blocks bound temporaries. This is geometric
anisotropy, not a flow-error metric; evaluate achieved metric-space
quality and strict acceptance separately.
