# SPDX-License-Identifier: GPL-2.0-only
import tempfile
import unittest
from pathlib import Path

from vehicular_fl.config import MODULE, load_config


class ConfigTests(unittest.TestCase):
    def override(self, content):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "run.toml"
        path.write_text(content, encoding="utf-8")
        return path

    def test_explicit_values_override_preset_and_toml(self):
        path = self.override('rat = "nr"\nseed = 10\n[training]\nepochs = 2\n')
        config = load_config("smoke", path, rat="lte", rounds=1)
        self.assertEqual(config["rat"], "lte")
        self.assertEqual(config["seed"], 10)
        self.assertEqual(config["simulation"]["rounds"], 1)
        self.assertEqual(config["training"]["epochs"], 2)
        self.assertEqual(load_config("smoke")["training"]["epochs"], 1)

    def test_bologna_preset_and_relative_trace(self):
        preset = MODULE / "configs" / "bologna-1h.toml"
        self.assertEqual(load_config("bologna", preset)["simulation"]["rounds"], 12)
        path = self.override('[mobility]\nfcd = "trace.xml"\n')
        trace = load_config("bologna", path)["mobility"]["fcd"]
        self.assertEqual(Path(trace), (path.parent / "trace.xml").resolve())

    def test_invalid_values_fail_before_setup(self):
        for content in (
            "[simulation]\nquorum = 3",
            "[simulation]\ndeadline = 10",
            "[training]\nepoch = 2",
            "[training]\nlearning_rate = nan",
            "[network]\nnr_pattern = 42",
            "[mobility]\nclients = 0",
        ):
            with (
                self.subTest(content=content),
                self.assertRaises((ValueError, TypeError)),
            ):
                load_config("smoke", self.override(content))
