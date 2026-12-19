"""Native/NumPy parity, optional import boundaries and snapshot verification."""

import json
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import meshio
import numpy as np

from eonmesh import bundle, spr, spr_metric
from eonmesh.config import load_json
from eonmesh.quality import analyze
from eonmesh.viewer import EXAMPLES
from tests.test_spr import cavity

HAS_NATIVE = find_spec("_eonmesh_spr") is not None
HAS_CAD = all(find_spec(x) for x in ("scipy", "gmsh", "igl"))


def write_fixture(root, backend):
    x, t, r = cavity()
    a = analyze(x, t, r)
    np.savez(
        root / "mesh.npz",
        format=1,
        points=x,
        cells=t,
        regions=r,
        exterior_faces=a.faces,
        exterior_tags=np.full(len(a.faces), 3),
    )
    cfg = dict(
        version=1,
        units="mm",
        geometry=dict(type="tet_mesh", path="mesh.npz"),
        spr=dict(backend=backend, ratio=1, smooth=False, target=1, max_seeds=1),
    )
    path = root / "input.json"
    path.write_text(json.dumps(cfg), encoding="utf8")
    return path


class SprBackendSelection(unittest.TestCase):
    def test_validation_and_lazy_import(self):
        self.assertNotIn("backend", spr.settings({}))  # older format-1 reports
        for config in (
            {"backend": "gpu"},
            {"backend": "native", "reconnect": False, "smooth": False},
        ):
            with self.assertRaisesRegex(ValueError, "backend|native|enable spr"):
                spr.settings(config)
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {"_eonmesh_spr": None}):
            root = Path(tmp)
            with patch.object(bundle, "_generate", side_effect=AssertionError("generator ran")):
                with self.assertRaisesRegex(ImportError, "_eonmesh_spr"):
                    bundle.build(write_fixture(root, "native"), root / "bad")
            self.assertFalse((root / "bad").exists())
            bundle.build(write_fixture(root, "python"), root / "python")
            bundle.check(root / "python")

    @unittest.skipUnless(HAS_CAD, "needs CAD extras")
    def test_spr_field_shared_only_within_each_stage_chain(self):
        # One field construction during build, one from the original snapshot
        # during check. The layer verifier shares that check's field.
        with (
            TemporaryDirectory() as tmp,
            patch.object(spr_metric, "tensors", wraps=spr_metric.tensors) as tensors,
        ):
            out = Path(tmp) / "mesh"
            bundle.build(EXAMPLES / "column-fsi.json", out)
            self.assertEqual(tensors.call_count, 2)
            bundle.check(out)
            self.assertEqual(tensors.call_count, 3)


@unittest.skipUnless(HAS_NATIVE, "build the C++20 SPR binding")
class NativeSPR(unittest.TestCase):
    def test_count_preserving_passes(self):
        p, t, r = cavity()
        # Two independent components exercise region selection and locks.
        x = np.vstack((p, p + [10, 0, 0]))
        t = np.vstack((t, t + len(p)))
        r = np.r_[r, r + 10]
        a = analyze(x, t, r)
        for matrix in (np.eye(3), np.array([[1.4, 0.1, 0.05], [0.1, 1.0, 0], [0.05, 0, 1.3]])):
            field = np.broadcast_to(matrix, (len(x), 3, 3))
            for controls in (
                dict(max_states=1),
                dict(max_seeds=1),
                dict(regions=[20]),
                dict(max_vertices=6),
                dict(max_vertices=10),
                dict(passes=2, smooth=True),
            ):
                with self.subTest(controls=controls):
                    config = {"target": 1, "smooth": False, **controls}
                    old = t.copy()
                    ref = spr.improve(x, t, r, a, None, field, config)
                    result = spr.improve(x, t, r, a, None, field, dict(config, backend="native"))
                    np.testing.assert_array_equal(old, t)
                    np.testing.assert_array_equal(ref[1], result[1])
                    np.testing.assert_allclose(ref[0], result[0], atol=1e-13, rtol=1e-13)
                    self.assertEqual(ref[2], result[2])
        layer = np.where(r == 10, 1, -1)
        y, u, log = spr.improve(
            x,
            t,
            r,
            a,
            layer,
            np.tile(np.eye(3), (len(x), 1, 1)),
            dict(target=1, backend="native", max_seeds=1),
        )
        np.testing.assert_array_equal(t[r == 10], u[r == 10])
        np.testing.assert_array_equal(x[: len(p)], y[: len(p)])
        self.assertEqual(log[0]["replaced"], 5)

    def test_protected_interface_and_invalid_arrays(self):
        import _eonmesh_spr

        x, t, r = cavity()
        # Split the fixture across material IDs while retaining paired faces.
        r[::2] = 20
        a = analyze(x, t, r)
        skip = np.zeros(len(t), dtype=int)
        metric = np.broadcast_to(np.eye(3).ravel(), (len(x), 9))

        def run(t=t, metric=metric, skip=skip, limit=256):
            return _eonmesh_spr.reconnect(x, t, r, metric, skip, 10, 10, limit, 1.0)

        out, _ = run(t=t.astype(np.int32, order="F"))
        b = analyze(x, out, r)
        np.testing.assert_array_equal(np.sort(a.faces, axis=1), np.sort(b.faces, axis=1))
        for bad in (
            dict(t=t - 1),
            dict(t=t.astype(float)),
            dict(skip=skip[:-1]),
            dict(skip=skip + 2),
            dict(metric=metric[:, :8]),
            dict(metric=-metric),
            dict(metric=metric * np.nan),
            dict(limit=0),
        ):
            with self.assertRaises(ValueError):
                run(**bad)

    def test_native_build_python_readback(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "native"
            bundle.build(write_fixture(root, "native"), path)
            stats = load_json(path / "spr.json")
            self.assertEqual(stats["settings"]["backend"], "native")
            self.assertEqual(stats["changed_cells"], 5)
            with patch.dict(sys.modules, {"_eonmesh_spr": None}):
                bundle.check(path)
            new = meshio.read(path / "volume.vtu")
            self.assertEqual(len(new.cells[0].data), 13)


if __name__ == "__main__":
    unittest.main()
