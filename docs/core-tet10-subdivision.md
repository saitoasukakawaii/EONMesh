# CORE-08B — bounded Tet10 reference-domain subdivision

Use the new array API without changing the existing CORE-08 root gate:

```python
from eonmesh.tet10_subdivision import audit_recursive

report = audit_recursive(points, cells, max_depth=12,
                         max_subcells=4094, max_total_subcells=200000)
```

The original explicit Tet10 node ordering is unchanged. Coordinates and
connectivity are immutable. The root audit remains blockwise and is run
once. Cells with a positive root Bernstein bound or a nonpositive root
sample are returned without subdivision. Only unresolved cells are
processed by the new reference-domain recursion.

For an unresolved subcell, bisect its longest edge in the symmetric
barycentric reference metric (deterministic edge ordering). Evaluate the
original cubic determinant on each child's mapped degree-three lattice;
recover the restricted Bernstein coefficients using the existing
interpolation matrix. The derivatives use the original reference
coordinates and the original cell normalization, so determinant bounds
are comparable across subcells. This is polynomial restriction by
interpolation, not a new physical mesh or a de Casteljau implementation.

A cell is positive only if the entire binary partition is covered by
leaves whose coefficient minima exceed the declared relative floor.
Nonpositive direct samples are reported as failures; a newly discovered
witness records original zero-based cell ID, barycentric location,
scaled determinant and depth. If any part remains inconclusive when
depth or work is exhausted, the cell stays unresolved. The per-cell and
global budgets count additional evaluated subcells, excluding the root
audit. Root lower bounds are retained for failed or unresolved cells;
for newly accepted cells the minimum of the covering leaf bounds is
reported.

The sufficient Bernstein bound holds mathematically in exact arithmetic.
The implemented check uses floating-point interpolation and a numerical
floor; it is not interval arithmetic or an exact certificate, and does
not establish global injectivity or inter-element intersection freedom.

## Manufactured regression evidence

The five new unit test methods passed in an isolated local geometry
harness with the original tet10_quality.py blob hash verified. Two
curved examples illustrate the difference from root-only checking:

| Geometry | Root minimum coefficient | Root minimum sampled determinant | Refined result |
| --- | ---: | ---: | --- |
| Positive curved cell | -0.02412648 | 0.16906083 | lower bound 0.13063847; 4 subcell evaluations |
| Hidden inversion | -0.95274099 | 0.06146041 | determinant -0.00829236 at barycentric (0.5, 0, 0, 0.5); 5 subcell evaluations |

The tests independently compute the determinant through complex-step
differentiation of explicit shape values, check 256 deterministic
sample points in the positive cell, verify the negative witness,
exercise scale invariance and ensure budget exhaustion never accepts
a partially checked partition. These are synthetic geometry checks,
not patient-mesh, production-scale or high-order optimization evidence.
Full repository CI remains required before merge.

```bash
python -m unittest -v tests.test_tet10_subdivision
```
