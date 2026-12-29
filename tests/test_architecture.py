"""Keep mesh kernels and stage verification below the public workflow facade."""

import ast
import unittest
from pathlib import Path


def package_graph(root):
    """Static in-package imports, including imports inside functions."""
    graph = {}
    for source in root.glob("*.py"):
        deps = set()
        for node in ast.walk(ast.parse(source.read_text(encoding="utf8"))):
            if isinstance(node, ast.ImportFrom):
                if node.level == 1:
                    if node.module:
                        deps.add(node.module.split(".")[0])
                    else:
                        deps.update(n.name for n in node.names)
                elif node.module == "eonmesh":
                    deps.update(n.name for n in node.names)
                elif (node.module or "").startswith("eonmesh."):
                    deps.add(node.module.split(".")[1])
            elif isinstance(node, ast.Import):
                deps.update(
                    n.name.split(".")[1] for n in node.names if n.name.startswith("eonmesh.")
                )
        graph[source.stem] = deps
    return {k: v & graph.keys() for k, v in graph.items()}


def reachable(graph, name):
    found = set()
    todo = list(graph[name])
    while todo:
        dep = todo.pop()
        if dep not in found:
            found.add(dep)
            todo.extend(graph[dep])
    return found


class TestArchitecture(unittest.TestCase):
    def test_stage_direction(self):
        graph = package_graph(Path(__file__).resolve().parents[1] / "eonmesh")
        for name in (
            "schema",
            "bundle_io",
            "bundle_geometry",
            "surface_distance",
            "surface_certificate",
            "surface_match",
            "surface_fidelity",
            "_native",
            "quality",
            "spr_metric",
            "spr",
            "spr_audit",
            "tet_evidence",
            "tet_pipeline",
            "layer_opt",
            "layer_opt_audit",
        ):
            with self.subTest(module=name):
                unexpected = reachable(graph, name) & {
                    "bundle",
                    "config",
                    "cli",
                    "viewer",
                    "gui",
                    name,
                }
                self.assertFalse(unexpected, f"{name} depends on {unexpected}")

        # Selection is handed in by the audit stage. Numerical optimization
        # must not pull the CAD generator or surface construction back in.
        self.assertFalse(reachable(graph, "layer_opt") & {"cad_layers", "cad_plan", "surface"})

    def test_old_validation_imports(self):
        from eonmesh import config, schema

        for name in ("keys", "number", "vector", "is_outlet", "SCALES", "load_json"):
            self.assertIs(getattr(config, name), getattr(schema, name))


if __name__ == "__main__":
    unittest.main()
