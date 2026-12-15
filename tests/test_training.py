import unittest

import numpy as np
import torch

from scripts.train_change import ChangeNet, criterion, histogram_metrics, translate
from scripts.vlm_smoke import pixel_change_roi


class TrainingTests(unittest.TestCase):
    def test_histogram_perfect_separation_and_fixed_threshold(self):
        hist = np.zeros(512, dtype=np.int64)
        hist[20], hist[256 + 180] = 9, 3
        self.assertEqual(histogram_metrics(hist)["f1"], 1)
        self.assertEqual(histogram_metrics(hist, 200)["recall"], 0)

    def test_change_model_output_and_loss_mask(self):
        net = ChangeNet(multiscale=True, attention=True).eval()
        a = torch.zeros(1, 3, 32, 32)
        logits = net(a, a)
        self.assertEqual(tuple(logits.shape), (1, 1, 32, 32))
        target = torch.zeros_like(logits)
        target[..., 0, 0] = -1
        scores = criterion(logits, target, "bce-dice", None)
        modified = logits.clone()
        modified[..., 0, 0] = 100
        torch.testing.assert_close(scores, criterion(modified, target, "bce-dice", None))

    def test_shift_and_roi(self):
        x = torch.tensor([[[[1, 2, 3, 4]]]])
        self.assertEqual(translate(x, 1).tolist(), [[[[0, 1, 2, 3]]]])
        self.assertEqual(translate(x, -1).tolist(), [[[[2, 3, 4, 0]]]])
        mask = np.zeros((3, 6), dtype=bool)
        mask[1:, 2:5] = True
        self.assertEqual(pixel_change_roi(mask), (2, 1, 5, 3))
