"""MESH-54: source-bound nonnested neutral FSI to native import pipeline.

No native checkpoint signatures or reduced vectors are synthesized.
The actual EONSim solver is responsible for accepting the import and
advancing the next time step. Reference and strict-current modes are
explicit, with no fallback between them.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import bundle, fsi_kinematic_transfer as kin
from . import fsi_reference_projection as ref, native_state as native, restart_bridge as bridge
from .config import keys, load_json


def settings(config):
    keys(config, ("native",), ("mode", "reference", "current"))
    controls = native.settings(config["native"])
    mode = config.get("mode", "reference")
    if mode not in ("reference", "strict_current"):
        raise ValueError("unknown nonnested restart mode")
    if controls["rcr_count"]:
        raise ValueError("nonnested restart v1 does not support RCR")
    if mode == "strict_current" and controls["scheme"] not in ("backward_euler", "bdf2"):
        raise ValueError("strict current restart requires BE/BDF2")
    reference = ref.settings(config.get("reference", {}))
    # No hidden correction inside the intermediate reference projection.
    for k in ("enforce_cellwise_incompressibility", "enforce_pressure_space_incompressibility",
              "enforce_current_momentum"):
        if reference.get(k, False):
            raise ValueError("reference stage must not contain a velocity correction")
    if mode == "reference" and config.get("current") is not None:
        raise ValueError("current settings require strict_current mode")
    current = kin.settings(config.get("current", {})) if mode == "strict_current" else None
    return dict(native=controls, mode=mode, reference=reference, current=current)


def _regular(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing or nonregular nonnested archive file: " + str(path))
    return path


def _state(directory, data, fields, receipt):
    directory.mkdir()
    path = directory / "reference-state.npz"
    ref._state(path, data, fields)
    record = dict(receipt, state_sha256=bundle._hash(path))
    bundle._write_json(directory / "state.json", record)
    _read_state(directory, data, set(fields), record)
    return record


def _read_state(directory, data, names, receipt=None):
    record = load_json(_regular(directory / "state.json"))
    path = _regular(directory / "reference-state.npz")
    if (not isinstance(record, dict) or record.get("format") != 1
            or record.get("schema") != "eonmesh.neutral-fsi-state"
            or record.get("native_restart_compatible") is not False
            or record.get("state_sha256") != bundle._hash(path)
            or (receipt is not None and record != receipt)):
        raise ValueError("neutral archive receipt differs")
    with np.load(path, allow_pickle=False) as f:
        version = f["format"]
        if (set(f.files) != {"format", "points", "cells", "regions", *names}
                or version.shape != () or version.dtype.kind not in "iu" or version.item() != 1
                or any(not np.array_equal(f[k], v)
                       for k, v in zip(("points", "cells", "regions"), data[:3]))):
            raise ValueError("neutral archive geometry or schema differs")
        result = {k: f[k] for k in names}
        if any(v.dtype != np.dtype(np.float64) or not np.isfinite(v).all()
               for v in result.values()):
            raise ValueError("neutral archive requires finite float64 fields")
    return result, record


def _source_record(source, audit):
    return dict(format=1, schema="eonmesh.neutral-fsi-state",
                method="audited-native-source-snapshot", source=audit,
                target_manifest_sha256=bundle._hash(source / "manifest.json"),
                native_restart_compatible=False, requires_solver_import=True)


def _corrected_record(target, source_record, proposal_record, cfg, evidence_hash, diagnostics):
    return dict(format=1, schema="eonmesh.neutral-fsi-state",
                method="nonnested-current-kinematic-correction",
                source=source_record["source"],
                target_manifest_sha256=bundle._hash(target / "manifest.json"),
                source_state_sha256=source_record["state_sha256"],
                reference_state_sha256=proposal_record["state_sha256"],
                correction_settings=cfg, correction_evidence_sha256=evidence_hash,
                integrals=diagnostics, native_restart_compatible=False,
                requires_solver_import=True)


def _audit_import(target, target_partition, neutral, directory):
    """Reconstruct each expected import dataset directly, without repacking.

    The native reader still independently checks solver physics, prescribed
    slots and reduced constraints. This verifies the actual transport.
    """
    import h5py

    p, t, r, parts, partition_hash = bridge._parts(
        target, target_partition,
        native.settings(load_json(neutral / "state.json")["source"]["settings"])
        ["coordinate_tolerance_m"])
    receipt = load_json(_regular(neutral / "state.json"))
    source = receipt["source"]
    cfg = native.settings(source["settings"])
    fields = ref._schema(cfg["scheme"])
    values, _ = _read_state(neutral, (p, t, r), set(fields), receipt)
    if any(v.shape != (len(p), fields[k]) for k, v in values.items()):
        raise ValueError("import neutral field shape differs")
    glob = source["global_state"]
    token = glob["transfer_physics_signature"]
    if len(token) != 2 or any(type(i) not in (int, float) or not 0 <= i <= 2**32-1
                              or i != int(i) for i in token):
        raise ValueError("invalid solver-exported physics identity")
    physics = (int(token[0]) << 32) | int(token[1])
    clock = source["checkpoint"]
    step, time, dt = clock["step"], clock["time"], clock["next_dt"]
    manifest = _regular(directory / "manifest")
    expected_manifest = f"{bridge.SCHEMA} {len(parts)} {step} {time:.17g} {dt:.17g} {physics}\n"
    if manifest.read_text() != expected_manifest:
        raise ValueError("import manifest clock or identity differs")
    names = {"manifest", "transfer.json", *(f"transfer_rank{i}.h5" for i in range(len(parts)))}
    if {p.name for p in directory.iterdir()} != names:
        raise ValueError("unexpected native import file set")
    rows = []
    for rank, part in enumerate(parts):
        m = part["meta"]
        ids = part["match"]
        expected = dict(metadata=np.array([1, *map(int, m[1:7]), physics, step], dtype=np.uint64),
                        clock=np.array([time, dt], dtype=np.float64),
                        node_ids=part["ids"], coordinates=part["points"],
                        algebra_ids=part["algebra"], owners=part["owners"],
                        cell_ids=part["cell_ids"], cell_nodes=part["cells"],
                        cell_tags=part["regions"], face_nodes=part["faces"],
                        face_tags=part["face_tags"])
        expected.update({k: v[ids] for k, v in values.items()})
        expected.update({k: np.asarray(v, dtype=np.float64) for k, v in glob.items()
                         if k != "transfer_physics_signature"})
        file = _regular(directory / f"transfer_rank{rank}.h5")
        digest = bundle._hash(file)
        with h5py.File(file, "r") as f:
            if set(f.keys()) != set(expected):
                raise ValueError("import HDF5 dataset set differs")
            for k, v in expected.items():
                data = f[k]
                v = np.asarray(v).ravel()
                if (not isinstance(data, h5py.Dataset)
                        or data.shape != v.shape or data.dtype != v.dtype
                        or not np.array_equal(data[:], v)):
                    raise ValueError("import HDF5 dataset differs: " + k)
        if bundle._hash(file) != digest:
            raise ValueError("native import changed during audit")
        rows.append(dict(rank=rank, file=file.name, sha256=digest,
                         partition_sha256=part["sha256"], local_nodes=len(ids),
                         owned_nodes=int(m[3])))
    report = dict(format=1, schema=bridge.SCHEMA, source=source,
        target_manifest_sha256=bundle._hash(target / "manifest.json"),
        neutral_state_sha256=receipt["state_sha256"],
        neutral_receipt_sha256=bundle._hash(neutral / "state.json"),
        target_partition_manifest_sha256=partition_hash, physics_signature=str(physics),
        scheme=cfg["scheme"], step=step, time=time, next_dt=dt, ranks=rows,
        manifest_sha256=bundle._hash(manifest), native_restart_compatible=False,
        requires_solver_import=True)
    if load_json(_regular(directory / "transfer.json")) != report:
        raise ValueError("native import receipt differs from reconstructed datasets")
    # The verified packed file is shared by all ranks. Recheck each distinct
    # file once, including the producer receipt, rather than rehashing the
    # entire HDF5 partition for every reconstructed import rank.
    bridge._verify_partition_files(target_partition, parts)
    if bundle._hash(target_partition / "manifest.yaml") != partition_hash:
        raise ValueError("target partition manifest changed")
    return report


def _hash_archive(root):
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("symlink in nonnested archive")
        if path.is_file() and path != root / "pipeline.json":
            files[path.relative_to(root).as_posix()] = bundle._hash(path)
    return files


def _audit(source, target, source_partition, checkpoint, target_partition, root, cfg):
    old, original, source_audit = native.read(source, source_partition, checkpoint, cfg["native"])
    # Independently reconstruct the source partition and bind its identities
    # to the already audited native checkpoint.
    _, _, _, source_parts, source_partition_hash = bridge._parts(
        source, source_partition, cfg["native"]["coordinate_tolerance_m"])
    if (source_partition_hash != source_audit["partition_manifest_sha256"]
            or [part["sha256"] for part in source_parts] !=
            [row["partition_sha256"] for row in source_audit["ranks"]]):
        raise ValueError("source native partition differs from checkpoint audit")
    source_neutral = root / "source-neutral"
    actual, source_record = _read_state(source_neutral, old, set(original))
    expected = dict(_source_record(source, source_audit),
                    state_sha256=bundle._hash(source_neutral / "reference-state.npz"))
    if source_record != expected or any(not np.array_equal(actual[k], original[k]) for k in original):
        raise ValueError("source neutral snapshot differs from actual native checkpoint")

    reference = root / "reference"
    proposal_record = ref.verify(source, target, source_neutral, reference)
    if proposal_record["projection_settings"] != cfg["reference"]:
        raise ValueError("reference projection settings differ")
    from .partition import _load
    new = _load(target)
    proposal, _ = _read_state(reference, new, set(original), proposal_record)
    final = reference
    if cfg["mode"] == "strict_current":
        final = root / "corrected"
        result, rec = _read_state(final, new, set(original))
        path = _regular(final / "correction.npz")
        with np.load(path, allow_pickle=False) as f:
            evidence = {k: f[k] for k in f.files}
        diagnostic = kin.verify(old, new, original, proposal, cfg["native"]["scheme"],
                                result, evidence, cfg["current"])
        expected = _corrected_record(target, source_record, proposal_record,
                                     cfg["current"], bundle._hash(path), diagnostic)
        expected["state_sha256"] = bundle._hash(final / "reference-state.npz")
        if not bundle._consistent(rec, expected):
            raise ValueError("strict current correction receipt differs")
    elif (root / "corrected").exists():
        raise ValueError("reference mode must not contain a corrected state")
    packed = _audit_import(target, target_partition, final, root / "import")
    # Reject changes to the source partition during projection/import replay.
    bridge._verify_partition_files(source_partition, source_parts)
    if bundle._hash(source_partition / "manifest.yaml") != source_partition_hash:
        raise ValueError("source partition manifest changed")
    return dict(format=1, schema="eonmesh.nonnested-fsi-import-pipeline",
                settings=cfg, source_manifest_sha256=bundle._hash(source / "manifest.json"),
                target_manifest_sha256=bundle._hash(target / "manifest.json"),
                source_checkpoint=source_audit["checkpoint"],
                source_physics_identity=source_audit["global_state"]["transfer_physics_signature"],
                target_partition_manifest_sha256=packed["target_partition_manifest_sha256"],
                import_manifest_sha256=packed["manifest_sha256"],
                files_sha256=_hash_archive(root), native_restart_compatible=False,
                requires_solver_import=True, physical_continuation_verified=False)


def _paths(source, target, source_partition, checkpoint, target_partition):
    return tuple(Path(p).resolve(strict=True) for p in
                 (source, target, source_partition, checkpoint, target_partition))


def preflight(source, source_partition, checkpoint, config):
    """Read a real native checkpoint and report strict fixed-trace compatibility.

    No projection, native import, or solver advancement is attempted.
    """
    cfg=settings(config)
    if cfg["mode"]!="strict_current":
        raise ValueError("preflight requires strict_current mode")
    old,fields,audit=native.read(source,source_partition,checkpoint,cfg["native"])
    return dict(kin.fixed_trace_preflight(old,fields,cfg["native"]["scheme"],cfg["current"]),
                source=audit)


def export(source, target, source_partition, checkpoint, target_partition, destination, config):
    """Audit, project, optionally correct, pack, replay and atomically publish."""
    paths = _paths(source, target, source_partition, checkpoint, target_partition)
    source, target, source_partition, checkpoint, target_partition = paths
    out = Path(destination).absolute()
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    out = out.resolve()
    if any(out == p or out in p.parents or p in out.parents for p in paths):
        raise ValueError("nonnested archive must be separate from all inputs")
    cfg = settings(config)
    old, original, source_audit = native.read(source, source_partition, checkpoint, cfg["native"])
    if cfg["mode"]=="strict_current":
        gate=kin.fixed_trace_preflight(old,original,cfg["native"]["scheme"],cfg["current"])
        for level,report in gate["levels"].items():
            if not report["fixed_trace_compatible"]:
                raise kin.dp.FixedTraceFluxError(report,level)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".nonnested-restart-") as tmp:
        stage = Path(tmp) / "pipeline"
        stage.mkdir()
        source_neutral = stage / "source-neutral"
        source_record = _state(source_neutral, old, original, _source_record(source, source_audit))
        reference = stage / "reference"
        proposal_record = ref.export(source, target, source_neutral, reference, cfg["reference"])
        final = reference
        if cfg["mode"] == "strict_current":
            from .partition import _load
            new = _load(target)
            proposal, _ = _read_state(reference, new, set(original), proposal_record)
            result, evidence, _ = kin.project(old, new, original, proposal, cfg["native"]["scheme"],
                                              cfg["current"])
            diagnostics = kin.verify(old, new, original, proposal, cfg["native"]["scheme"],
                                     result, evidence, cfg["current"])
            # Prepare evidence outside final so _state retains exclusive directory creation.
            evidence_path = stage / "correction.tmp.npz"
            np.savez_compressed(evidence_path, **evidence)
            final = stage / "corrected"
            rec = _corrected_record(target, source_record, proposal_record, cfg["current"],
                                    bundle._hash(evidence_path), diagnostics)
            _state(final, new, result, rec)
            evidence_path.rename(final / "correction.npz")
        bridge.pack(target, final, target_partition, stage / "import")
        report = _audit(*paths, stage, cfg)
        bundle._write_json(stage / "pipeline.json", report)
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        stage.rename(out)
    return report


def verify(source, target, source_partition, checkpoint, target_partition, directory, config):
    paths = _paths(source, target, source_partition, checkpoint, target_partition)
    root = Path(directory).resolve(strict=True)
    cfg = settings(config)
    path = _regular(root / "pipeline.json")
    digest = bundle._hash(path)
    saved = load_json(path)
    if saved.get("settings") != cfg or saved.get("files_sha256") != _hash_archive(root):
        raise ValueError("nonnested pipeline settings or archive hashes differ")
    actual = _audit(*paths, root, cfg)
    if not bundle._consistent(saved, actual) or bundle._hash(path) != digest:
        raise ValueError("nonnested pipeline replay differs")
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("export", "verify"))
    for k in ("source", "target", "source_partition", "checkpoint", "target_partition", "directory"):
        parser.add_argument(k)
    parser.add_argument("--settings", required=True)
    a = parser.parse_args()
    op = export if a.mode == "export" else verify
    args = [getattr(a, k) for k in
            ("source", "target", "source_partition", "checkpoint", "target_partition", "directory")]
    try:
        report = op(*args, load_json(a.settings))
    except (ValueError, OSError, KeyError, RuntimeError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
