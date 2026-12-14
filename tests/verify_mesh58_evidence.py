"""MESH-58C: verify retained source and independent audit ZIPs offline.

This checks exact retained bytes and the accepted JSON receipt. It does
not perform a new physical solve or qualify strict-current continuation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

RECORD = Path(__file__).resolve().parents[1] / "docs/evidence/mesh-58b.json"


def _digest(path):
    h = hashlib.sha256()
    count = 0
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
            count += len(block)
    return count, h.hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def verify(source, audit, record=None):
    """Check both pinned ZIP identities and exact retained receipt, no network."""
    if record is None:
        record = json.loads(RECORD.read_text(encoding="utf-8"))
    if record["format"] != 1:
        raise ValueError("unsupported evidence record format")
    report = record["report"]
    if (report["format"] != 1 or report["artifact_id"] != record["source"]["artifact_id"]
            or report["source_run"] != record["source_run"]
            or report["artifact_sha256"] != record["source"]["sha256"]
            or report["real_checkpoint_audited"] is not True
            or report["strict_current_feasible"] is not False
            or report["physical_continuation_verified"] is not False
            or report["physical_case_rerun"] is not False):
        raise ValueError("inconsistent evidence scope or source identity")
    for name, path in (("source", source), ("audit", audit)):
        size, digest = _digest(path)
        if size != record[name]["size_bytes"] or digest != record[name]["sha256"]:
            raise ValueError(name + " ZIP size or SHA-256 differs")
    # Do not extract any archive or trust member paths. The pinned ZIP
    # itself is preserved, not repacked or replaced by a fresh run.
    with zipfile.ZipFile(audit) as z:
        if sorted(z.namelist()) != ["audit-python-versions.txt", "strict-current.json"]:
            raise ValueError("unexpected audit ZIP members")
        if z.getinfo("strict-current.json").file_size > 1024 * 1024:
            raise ValueError("audit receipt exceeds size cap")
        saved = json.loads(z.read("strict-current.json"))
        if _canonical(saved) != _canonical(report):
            raise ValueError("retained audit receipt differs")
    return {"format": 1, "source_zip_verified": True, "audit_zip_verified": True,
            "retained_receipt_verified": True, "source_run": record["source_run"],
            "audit_run": record["audit_run"], "strict_current_feasible": False,
            "physical_case_rerun": False,
            "scope": "byte and receipt identity only; not a new numerical validation"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("audit", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.source, args.audit), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
