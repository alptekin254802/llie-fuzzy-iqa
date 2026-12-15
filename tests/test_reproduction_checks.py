"""Offline checks for conversion, fold identity and matched reference removal."""

from collections import Counter
import unittest

import numpy as np
import pandas as pd

from analysis.reference_folds import split_map
from analysis.rlie_enriched import RECORD, assignments, group_kfold
from analysis.s20_references import ROOT, references, subsets
from evaluation.metrics import classical_pair, compute_psnr, compute_ssim


class ClassicalMetricTests(unittest.TestCase):
    def test_clip_and_truncate_only_enhancement(self):
        enhanced = np.tile(np.array([-0.1, 0.5, 1.1], np.float32), (9, 9, 1))
        original = enhanced.copy()
        pixels = np.tile(np.array([0, 127, 255], np.uint8), (9, 9, 1))
        reference = pixels.astype(np.float32) / 255
        for target in (reference, pixels):
            self.assertEqual(classical_pair(enhanced, target), (float("inf"), 1.0))
            self.assertTrue(np.isfinite(classical_pair(enhanced, target, fractional=True)[0]))
        np.testing.assert_array_equal(enhanced, original)

    def test_fractional_reference_and_legacy_path(self):
        rng = np.random.default_rng(1)
        x = rng.random((10, 10, 3), dtype=np.float32)
        y = rng.random(x.shape, dtype=np.float32)
        prior = y.copy()
        for fractional, value in [(False, (x * 255).astype(np.uint8)), (True, x)]:
            self.assertEqual(
                classical_pair(x, y, fractional=fractional),
                (compute_psnr(value, y), compute_ssim(value, y)),
            )
        np.testing.assert_array_equal(y, prior)


class GroupTests(unittest.TestCase):
    def test_original_text_folds(self):
        labels = (
            pd.read_csv(RECORD, dtype={"scene": str}).query("dataset == 'rlie'").reset_index(drop=True)
        )
        self.assertTrue(labels.scene.astype(int).eq(labels.name.str[:3].astype(int)).all())
        padded = labels.assign(scene=labels.name.str[:3])
        text = assignments(padded, "text")
        self.assertTrue(text.test_fold.equals(labels.test_fold))
        self.assertEqual(len(text.drop_duplicates()), 154)
        numeric = assignments(padded, "numeric")
        self.assertEqual((text.test_fold != numeric.test_fold).sum(), 1240)
        with self.assertRaises(ValueError):
            assignments(padded.iloc[:-1], "text")

    def test_lexical_before_shuffle(self):
        scenes = np.array(["001", "002", "010", "011", "100"])
        shuffled = np.random.default_rng(42).permutation(["1", "10", "100", "11", "2"])
        got = [str(int(scenes[test[0]])) for _, test in group_kfold(scenes, 5, 42)]
        self.assertEqual(got, shuffled.tolist())

    def test_no_reference_crosses_grouped_folds(self):
        table = split_map()
        self.assertEqual(len(table), 485)
        self.assertEqual(table.groupby("rgb_sha256").reference_fold.nunique().max(), 1)
        self.assertEqual((table.original_folds > 1).sum(), 136)

    def test_whole_reference_draws(self):
        matches = pd.read_csv(ROOT / "results/studies/records/squarelol_lol_scene_matches.csv")
        ref = references()
        best = set(matches.loc[matches.shared_source, "best_our485"])
        target = {ref[n] for n in best}
        sizes = Counter(ref.values())
        target_sizes = Counter(sizes[h] for h in target)
        self.assertEqual(len(target), 231)
        self.assertEqual(sum(ref[n] in target for n in set(ref) - best), 73)
        draws = list(subsets(ref, target))
        self.assertEqual([s for s, _ in draws], list(range(1, 21)))
        for _, removed in draws:
            self.assertEqual(Counter(sizes[h] for h in removed), target_sizes)
            self.assertEqual(sum(sizes[h] for h in removed), 304)
            self.assertTrue(removed & target)
            self.assertTrue(all(h in removed for h, n in sizes.items() if n in (4, 6)))


if __name__ == "__main__":
    unittest.main()
