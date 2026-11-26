import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "install the deep extra for PyTorch tests")
class LossTests(unittest.TestCase):
    def test_weight_zero_equivalent_to_cross_entropy(self):
        import torch
        import torch.nn.functional as F
        from provenance.losses import alignment_loss
        a = torch.tensor([[2., 1.], [1., 2.]])
        b = torch.tensor([[1., 2.], [2., 1.]])
        y = torch.tensor([0, 1])
        expected = (F.cross_entropy(a, y) + F.cross_entropy(b, y)) / 2
        self.assertTrue(torch.allclose(alignment_loss(a, b, y, 0), expected))

    def test_consistency_penalty_and_gradients(self):
        import torch
        from provenance.losses import alignment_loss
        a = torch.tensor([[4., -4.]], requires_grad=True)
        b = torch.tensor([[-4., 4.]], requires_grad=True)
        y = torch.tensor([0])
        self.assertGreater(alignment_loss(a, b, y, 1).item(),
                           alignment_loss(a, b, y, 0).item())
        self.assertTrue(torch.allclose(alignment_loss(a, a, y, 1),
                                      alignment_loss(a, a, y, 0), atol=1e-7))
        alignment_loss(a, b, y, 1).backward()
        self.assertTrue(torch.isfinite(a.grad).all())
        self.assertTrue(torch.isfinite(b.grad).all())


if __name__ == "__main__":
    unittest.main()
