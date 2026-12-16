#!/usr/bin/env python3
"""CPU-only: exercise the shared server's GPU selection with a minimal DeepSeek GGUF header."""
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import app
from dsv4_engine import engine_args


def gguf_string(value):
    return struct.pack("<Q", len(value)) + value


class Selection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name)
        (self.model / "model.gguf").write_bytes(
            struct.pack("<4sIQQ", b"GGUF", 3, 0, 1) + gguf_string(b"general.architecture")
            + struct.pack("<I", 8) + gguf_string(b"deepseek41"))

    def parse(self, env, *args):
        with patch.dict(os.environ, env, clear=True):
            result = app.parse_args(["--model", str(self.model), *args])
            return result.devices, os.environ.get("CUDA_VISIBLE_DEVICES"), engine_args(result)

    def test_six_visible_is_still_tp3_by_default(self):
        devices, mask, native = self.parse({"CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5"})
        self.assertEqual((devices, mask), ("0,1,2", "0,1,2,3,4,5"))
        self.assertNotIn("--tp 6", native)

    def test_explicit_six_ranks_preserve_requested_order(self):
        devices, mask, native = self.parse({"CUDA_VISIBLE_DEVICES": "5,4,3,2,1,0,6", "QE_RUNSH_DEVICES": "given"},
                                           "--devices", "2,0,5,4,1,6")
        self.assertEqual((devices, mask), ("0,1,2,3,4,5", "3,5,0,1,4,6"))
        self.assertIn("--tp 6", native)

    def test_run_sh_generated_list_does_not_override_stock_tp3(self):
        devices, _, _ = self.parse({"CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5", "QE_RUNSH_DEVICES": "all"},
                                    "--devices", "0,1,2,3,4,5")
        self.assertEqual(devices, "0,1,2")

    def test_legacy_qe_masks_keep_first_three_in_mask_order(self):
        for mask, ordinals in (("5,4,3,2", "0,1,2,3"), ("5,4,3,2,1", "0,1,2,3,4"),
                               ("5,4,3,2,1,0", "0,1,2,3,4,5")):
            with self.subTest(mask=mask, launch="run.sh"):
                devices, visible, native = self.parse(
                    {"QE_DEVICES": mask, "CUDA_VISIBLE_DEVICES": mask, "QE_RUNSH_DEVICES": "qe"},
                    "--devices", ordinals)
                self.assertEqual((devices, visible), ("0,1,2", mask))
                self.assertNotIn("--tp 6", native)
            with self.subTest(mask=mask, launch="direct"):
                devices, visible, native = self.parse({"QE_DEVICES": mask})
                self.assertEqual((devices, visible), ("0,1,2", mask))
                self.assertNotIn("--tp 6", native)

    def test_dsv4_nc_opts_in_to_tp6_with_a_legacy_mask(self):
        mask = "5,4,3,2,1,0"
        devices, visible, native = self.parse(
            {"DSV4_NC": "6", "QE_DEVICES": mask, "CUDA_VISIBLE_DEVICES": mask, "QE_RUNSH_DEVICES": "qe"},
            "--devices", "0,1,2,3,4,5")
        self.assertEqual((devices, visible), ("0,1,2,3,4,5", mask))
        self.assertIn("--tp 6", native)

    def test_rejects_bad_selection_before_loading_weights(self):
        for env, args, msg in (
            ({"DSV4_NC": "6", "CUDA_VISIBLE_DEVICES": "0,1,2"}, (), "6.*3"),
            ({"DSV4_NC": "6", "CUDA_VISIBLE_DEVICES": "5,4,3,2,1", "QE_RUNSH_DEVICES": "qe"},
             ("--devices", "0,1,2,3,4"), "6.*5"),
            ({"DSV4_NC": "4"}, (), "DSV4_NC"),
            ({"DSV4_NC": "6"}, ("--devices", "0,1,2"), "6.*3"),
            ({"CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5"}, ("--devices", "0,1,2,3,4,6"), "index 6"),
            ({}, ("--devices", "0,1,2,3,4,4"), "repeats"),
            ({"CUDA_VISIBLE_DEVICES": "0,1,2,3,4,4"}, ("--devices", "0,1,2,3,4,5"), "repeats"),
        ):
            with self.subTest(env=env, args=args), self.assertRaisesRegex(SystemExit, msg):
                self.parse(env, *args)


if __name__ == "__main__":
    unittest.main()
