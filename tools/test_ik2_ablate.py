"""Unit tests for tools/ik2_ablate.py: GGUF multi-direction bank layout, harmless orthogonalization,
Gram-Schmidt orthonormality, range masks, and layer collapse (no GPU required)."""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ik2_ablate as IA  # noqa: E402


class BankIO(unittest.TestCase):
    def test_bank_roundtrip_and_unsteered_points(self):
        rng = np.random.default_rng(42)
        P, K, C = 48, 3, 64
        raw = rng.standard_normal((P, K, C))
        raw[0] = 0.0
        raw[47] = 0.0
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "bank.gguf"
            IA.write_bank_gguf(p, raw, scope="visit", site="stream_moe", scale=1.15)
            got, md = IA.read_bank_gguf(p)
            self.assertEqual(got.shape, (P, K, C))
            self.assertEqual(md["general.architecture"], "controlvector")
            self.assertEqual(md["maya.ablate.scope"], "visit")
            self.assertEqual(md["maya.ablate.site"], "stream_moe")
            self.assertAlmostEqual(float(md["maya.ablate.scale"]), 1.15, places=5)
            self.assertEqual(md["maya.ablate.n_steered"], 46)
            np.testing.assert_array_equal(got[0], np.zeros((K, C), dtype=np.float32))
            np.testing.assert_array_equal(got[47], np.zeros((K, C), dtype=np.float32))
            for pt in (1, 17, 46):
                for k in range(K):
                    self.assertAlmostEqual(float(np.linalg.norm(got[pt, k])), 1.0, places=5)

    def test_diff_ortho_and_gram_schmidt(self):
        rng = np.random.default_rng(7)
        N, P, C = 32, 48, 128
        b_base = rng.standard_normal((P, C)) * 3.0
        r1 = rng.standard_normal((P, C))
        r2 = rng.standard_normal((P, C))
        r3 = rng.standard_normal((P, C))

        harmless = b_base[None, :, :] + rng.standard_normal((N, P, C)) * 0.1
        h1 = harmless + r1[None, :, :] + 0.5 * b_base[None, :, :]
        h2 = harmless + r2[None, :, :]
        h3 = harmless + r3[None, :, :]

        d1 = IA.diff_direction(h1, harmless, ortho_harmless=True)
        d2 = IA.diff_direction(h2, harmless, ortho_harmless=True)
        d3 = IA.diff_direction(h3, harmless, ortho_harmless=True)

        # Orthogonal to harmless mean at every point
        b_mean = harmless.mean(axis=0)
        b_unit = b_mean / np.linalg.norm(b_mean, axis=-1, keepdims=True)
        self.assertLess(float(np.max(np.abs(np.sum(d1 * b_unit, axis=-1)))), 1e-12)

        V = IA.orthonormalize_directions([d1, d2, d3])
        self.assertEqual(V.shape, (P, 3, C))
        for p in range(P):
            G = V[p] @ V[p].T
            np.testing.assert_allclose(G, np.eye(3), atol=1e-12)

    def test_visit_to_layer_and_range_spec(self):
        rng = np.random.default_rng(9)
        vd = rng.standard_normal((48, 32))
        ld = IA.visit_to_layer_dirs(vd)
        self.assertEqual(ld.shape, (24, 32))
        for l in range(24):
            self.assertAlmostEqual(float(np.linalg.norm(ld[l])), 1.0, places=10)
        m = IA.parse_range_spec("2..5,18..20", 48)
        self.assertEqual(sum(m), 7)
        self.assertFalse(m[1])
        self.assertTrue(m[2])
        self.assertTrue(m[5])
        self.assertFalse(m[6])
        self.assertTrue(m[18])
        self.assertTrue(m[20])


if __name__ == "__main__":
    unittest.main()
