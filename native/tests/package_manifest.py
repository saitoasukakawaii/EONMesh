"""Build a portable file manifest for the SDK after installation."""
import hashlib
import json
import os
import sys
from pathlib import Path

root = Path(sys.argv[1])
files = {p.relative_to(root).as_posix(): p for p in root.rglob("*")
         if p.is_file() and p != root / "manifest.json"}
required = {"include/eonmesh/sdk.h", "dotnet/EonMesh.cs"}
if sys.platform == "win32":
    required.add("bin/eonmesh_sdk.dll")
else:
    required.update(("lib/libeonmesh_sdk.so", "lib/libeonmesh_core.a",
                     "lib/libeonmesh_mpi.a", "lib/cmake/EONMesh/EONMeshConfig.cmake"))
    if not any(name.endswith(".whl") for name in files):
        raise ValueError("missing Python wheel")
if not required.issubset(files):
    raise ValueError(f"missing SDK files {required.difference(files)}")
manifest = dict(native="0.4.0", abi=1, commit=os.environ.get("SOURCE_COMMIT"),
                sha256={name: hashlib.sha256(path.read_bytes()).hexdigest()
                        for name, path in sorted(files.items())})
(root/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf8")
