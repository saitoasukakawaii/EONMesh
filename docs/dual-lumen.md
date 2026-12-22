# Two flow channels in one elastic wall

An axial dual-lumen reconstruction can contain two open fluid paths enclosed by one wall and a continuous septum. A meshing defect can also split a fluid mesh. Declare the expected fluid count in the import recipe before building. Never infer an exemption from the number found by the audit.

```json
{
  "version": 1,
  "geometry": {"type": "tet_mesh", "path": "fsi.npz", "fluid_components": 2},
  "units": "mm",
  "quality": {"min_mean_ratio": 0.005}
}
```

Use the default of one when a reviewed opening connects the lumens. Two requires region 10 for fluid, region 20 for a common solid, two face-connected fluid components with disjoint node sets, and a single connected solid. Each channel must have one connected inlet patch (1), one connected outlet patch (2) and an interface (3). Continue to check boundary orientation, closedness, nonmanifold edges, element quality and the pairing of the split domains. The saved recipe drives both build and re-import audits.

The example threshold is a rejection floor for exploratory geometry. Check low-quality tails, local thickness resolution and time and space refinement before using results quantitatively. Separate physical conditions per opening or different material laws for flap and wall require additional modeling.

Run `tests/test_topology.py` for negative cases and EONMedImage's `tests/test_axial_fsi.py` with EONMesh importable for both connected and separated re-imports. Keep patient volumes, cropped geometry, local study paths and solver output outside the repository.
