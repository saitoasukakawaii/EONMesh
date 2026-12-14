import copy
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from tests import verify_mesh58_evidence as ev


class Mesh58EvidenceTests(unittest.TestCase):
    def test_pinned_record_scope(self):
        rec = json.loads(ev.RECORD.read_text(encoding="utf-8"))
        self.assertEqual(rec["source"]["artifact_id"], 16716964797)
        self.assertEqual(rec["audit"]["artifact_id"], 16720513844)
        self.assertEqual(rec["source"]["sha256"], rec["report"]["artifact_sha256"])
        self.assertEqual(rec["report"]["source_checkpoint"]["step"], 3)
        self.assertIs(rec["report"]["strict_current_feasible"], False)
        for mode in ("weak_p1", "cellwise_p0"):
            for level in ("endpoint", "previous"):
                row = rec["report"]["modes"][mode]["independent"][level]
                self.assertGreater(row["dual_objective"], row["tolerance"])
                self.assertIs(row["zero_divergence_and_momentum_feasible"], False)

    def test_exact_byte_and_receipt_verification(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, audit = root / "source.zip", root / "audit.zip"
            with zipfile.ZipFile(source, "w") as z:
                z.writestr("synthetic", "not the physical archive")
            rec = json.loads(ev.RECORD.read_text(encoding="utf-8"))
            size, digest = ev._digest(source)
            rec["source"].update(size_bytes=size, sha256=digest)
            rec["report"]["artifact_sha256"] = digest

            def write_audit(report):
                with zipfile.ZipFile(audit, "w") as z:
                    z.writestr("strict-current.json", json.dumps(report))
                    z.writestr("audit-python-versions.txt", "synthetic")
                size, digest = ev._digest(audit)
                rec["audit"].update(size_bytes=size, sha256=digest)

            write_audit(rec["report"])
            self.assertTrue(ev.verify(source, audit, rec)["retained_receipt_verified"])
            original = source.read_bytes()
            source.write_bytes(original + b"tamper")
            with self.assertRaisesRegex(ValueError, "source ZIP"):
                ev.verify(source, audit, rec)
            source.write_bytes(original)
            original_audit = audit.read_bytes()
            audit.write_bytes(original_audit + b"tamper")
            with self.assertRaisesRegex(ValueError, "audit ZIP"):
                ev.verify(source, audit, rec)
            audit.write_bytes(original_audit)
            bad = copy.deepcopy(rec["report"])
            bad["modes"]["weak_p1"]["independent"]["endpoint"]["minimax_residual"] = 0.
            write_audit(bad)
            with self.assertRaisesRegex(ValueError, "receipt differs"):
                ev.verify(source, audit, rec)
            write_audit(rec["report"])
            rec["report"]["physical_case_rerun"] = True
            with self.assertRaisesRegex(ValueError, "scope"):
                ev.verify(source, audit, rec)
