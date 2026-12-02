import contextlib
import io
import json
import os
import re
import unittest
from pathlib import Path

import torch

from langcolor_palette import PaletteGenerator
from langcolor_palette.__main__ import main
from langcolor_palette.model import E210Generator, lab_to_hex, sha256_file

GENERATOR_WEIGHTS = os.getenv("LANGCOLOR_E210_WEIGHTS")
ENCODER_WEIGHTS = os.getenv("LANGCOLOR_CLIP_WEIGHTS")


class UnitTests(unittest.TestCase):
    def test_lab_black_and_white(self):
        self.assertEqual(lab_to_hex((0, 0.5, 0.5)), "#000000")
        self.assertEqual(lab_to_hex((1, 0.5, 0.5)), "#FFFFFF")

    def test_generator_shape_and_sampling(self):
        model = E210Generator().eval()
        features = torch.zeros(2, 512)
        with torch.inference_mode():
            det = model(features)
            a = model(features, sample=True, rng=torch.Generator().manual_seed(42))
            b = model(features, sample=True, rng=torch.Generator().manual_seed(42))
        self.assertEqual(det.shape, (2, 5, 3))
        self.assertTrue(torch.all((det >= 0) & (det <= 1)))
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(det, a))

    def test_multiple_palettes_require_sampling(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            main(["--weights", "missing.safetensors", "--count", "2", "a prompt"])
        self.assertEqual(error.exception.code, 2)


@unittest.skipUnless(GENERATOR_WEIGHTS and ENCODER_WEIGHTS, "two real weights files are required")
class OfflineInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        manifest = Path(__file__).resolve().parents[1] / "weights.json"
        expected = json.loads(manifest.read_text())["generator"]["sha256"]
        if sha256_file(Path(GENERATOR_WEIGHTS)) != expected:
            raise ValueError("generator weights do not match the release candidate")
        cls.model = PaletteGenerator(GENERATOR_WEIGHTS, clip_weights=ENCODER_WEIGHTS, device="cpu")

    def test_legacy_reference_palette(self):
        self.assertEqual(
            self.model.generate("ocean blue summer beach"),
            ["#1E5ED9", "#2BB2DD", "#EAE1CB", "#997F5D", "#675335"],
        )

    def test_seeded_batch_is_reproducible(self):
        prompts = ["a quiet library under amber light"] * 3
        a = self.model.generate_batch(prompts, sample=True, seed=42)
        self.assertEqual(a, self.model.generate_batch(prompts, sample=True, seed=42))
        self.assertGreater(len(set(map(tuple, a))), 1)
        self.assertTrue(all(len(p) == 5 for p in a))
        self.assertTrue(all(re.fullmatch(r"#[0-9A-F]{6}", c) for p in a for c in p))
