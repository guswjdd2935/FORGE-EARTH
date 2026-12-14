import unittest
from zipfile import ZipFile
from io import BytesIO

import torch
from scripts.change_detection import Siamese, archive_pairs, measures


class ChangeDetectionTests(unittest.TestCase):
    def test_overlap_scores(self):
        result = measures(2, 1, 1, 6)
        self.assertAlmostEqual(result["f1"], 2 / 3)
        self.assertAlmostEqual(result["iou"], 0.5)

    def test_incomplete_archive(self):
        with ZipFile(BytesIO(), "w") as archive:
            archive.writestr("A/a.png", b"a")
            with self.assertRaises(ValueError):
                archive_pairs(archive)

    def test_output_shape_temporal_symmetry_and_gradient(self):
        torch.set_num_threads(1)
        a, b = (torch.rand(2, 3, 32, 32) for _ in range(2))
        for attention in (False, True):
            model = Siamese(attention=attention)
            changed = model(a, b)
            self.assertEqual(changed.shape, (2, 1, 32, 32))
            torch.testing.assert_close(changed, model(b, a))
            changed.mean().backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))
