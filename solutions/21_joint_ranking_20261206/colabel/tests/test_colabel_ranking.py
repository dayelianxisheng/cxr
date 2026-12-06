import unittest

import torch

from lib.losses import (
    CONSOLIDATION_INDEX,
    LUNG_OPACITY_INDEX,
    PNEUMONIA_INDEX,
    matched_view_ranking_loss,
)


class ColabelRankingTest(unittest.TestCase):
    def test_preserves_two_hard_negatives_and_prefers_same_view_colabel(self):
        for label in (CONSOLIDATION_INDEX, PNEUMONIA_INDEX):
            with self.subTest(label=label):
                logits = torch.zeros(6, 10)
                logits[:, label] = torch.tensor([0, 4, 3, 2, 1, 10])
                logits.requires_grad_()
                labels = torch.zeros_like(logits)
                labels[0, label] = 1
                labels[4:6, LUNG_OPACITY_INDEX] = 1
                views = torch.tensor([[2], [2], [2], [2], [2], [1]])
                loss, counts = matched_view_ranking_loss(
                    logits, labels, views, torch.ones_like(views, dtype=torch.bool), colabel=True,
                )

                loss.backward()
                self.assertEqual(counts[label].item(), 3)
                self.assertEqual(torch.where(logits.grad[:, label] > 0)[0].tolist(), [1, 2, 4])

    def test_missing_colabel_falls_back_without_reusing_negatives(self):
        for batch_size in (1, 2, 5):
            with self.subTest(batch_size=batch_size):
                logits = torch.arange(batch_size, dtype=torch.float32)[:, None].repeat(1, 10)
                labels = torch.zeros_like(logits)
                labels[0, PNEUMONIA_INDEX] = 1
                views = torch.full((batch_size, 1), 2)
                mask = torch.ones_like(views, dtype=torch.bool)

                expected_loss, expected_counts = matched_view_ranking_loss(logits, labels, views, mask)
                loss, counts = matched_view_ranking_loss(logits, labels, views, mask, colabel=True)

                self.assertEqual(counts[PNEUMONIA_INDEX].item(), min(3, batch_size - 1))
                torch.testing.assert_close(counts, expected_counts)
                torch.testing.assert_close(loss, expected_loss)
