# SPDX-License-Identifier: GPL-2.0-only
import tempfile
import unittest
from pathlib import Path

from vehicular_fl.config import load_config
from vehicular_fl.provenance import pair_digest, revision, source_digests


class ProvenanceTests(unittest.TestCase):
    def test_source_edits_invalidate_a_pair_without_a_git_commit(self):
        repo = Path(self.enterContext(tempfile.TemporaryDirectory()))
        files = [
            repo / "src/lte/model/lte-ue-phy.cc",
            repo / "contrib/nr/model/nr-qos-rule-classifier.cc",
            repo / "contrib/vehicular-fl/python/vehicular_fl/learning.py",
        ]
        for path in files:
            path.parent.mkdir(parents=True)
            path.write_text("initial", encoding="utf-8")
        self.assertIsNone(revision(repo / "contrib/nr"))
        config = load_config("smoke")
        config.update(
            versions={"ns3": "3.49", "nr": None},
            source_sha256=source_digests(repo),
            model={},
            dataset_sha256={},
            sites=[],
            vehicles=[],
        )
        initial = pair_digest(config)
        config.update(rat="nr", workers=2)
        config["versions"]["nr"] = "checkout"
        config["network"]["lte_fading_trace"] = "/another/location"
        self.assertEqual(initial, pair_digest(config))
        for path in files:
            with self.subTest(path=path):
                path.write_text("modified", encoding="utf-8")
                config["source_sha256"] = source_digests(repo)
                self.assertNotEqual(initial, pair_digest(config))
                path.write_text("initial", encoding="utf-8")
