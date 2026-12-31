"""Run on CPU with repository dependencies. No scans, weights or GPU."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from smoke_test_lora_memcheck import decode_batch


class DecoderTest(unittest.TestCase):
    def test_two_images_and_backward(self):
        import torch
        from segment_anything.modeling import MaskDecoder, TwoWayTransformer
        torch.manual_seed(42)
        decoder = MaskDecoder(transformer_dim=32, transformer=TwoWayTransformer(
            depth=1, embedding_dim=32, num_heads=4, mlp_dim=64)).eval()
        pe = torch.randn(1, 32, 4, 4)
        model = SimpleNamespace(prompt_encoder=SimpleNamespace(get_dense_pe=lambda: pe),
                                mask_decoder=decoder)
        x = torch.randn(2, 32, 4, 4, requires_grad=True)
        sparse = torch.randn(2, 2, 32)
        dense = torch.randn_like(x)
        masks = decode_batch(model, x, sparse, dense)
        self.assertEqual(tuple(masks.shape), (2, 1, 16, 16))
        for i in range(2):
            expected, _ = decoder(x[i:i+1], pe, sparse[i:i+1], dense[i:i+1], False)
            torch.testing.assert_close(masks[i:i+1], expected)
        masks.sum().backward()
        self.assertTrue(all(g.isfinite().all() and g.abs().sum() > 0 for g in x.grad))
        with self.assertRaises(ValueError):
            decode_batch(model, x, sparse[:1], dense)
