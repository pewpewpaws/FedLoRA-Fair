"""Run on CPU with repository dependencies. No scans, weights or GPU."""
import copy
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from smoke_test_lora_memcheck import (
    _make_flattened_linear8bit_class,
    _quantize_linear_layers_int8,
    decode_batch,
)


def _make_strict_2d3d_linear_class():
    import torch.nn as nn

    class Strict2D3DLinear(nn.Linear):
        """Mimics bitsandbytes 0.51.0 Linear8bitLt rank guard (2D/3D only)."""

        def __init__(self, in_features, out_features, bias=True, has_fp16_weights=False):
            super().__init__(in_features, out_features, bias=bias)
            self.state = SimpleNamespace(has_fp16_weights=has_fp16_weights, threshold=6.0)
            self.index = None

        def forward(self, x):
            if x.ndim not in (2, 3):
                raise ValueError("Only two or three dimensional matrices are supported for argument A")
            return super().forward(x)

    return Strict2D3DLinear


def _make_fake_bnb_module(strict_cls):
    import torch.nn as nn

    def fake_int8_params(data, requires_grad=False, has_fp16_weights=False):
        return nn.Parameter(data, requires_grad=requires_grad)

    fake_bnb_nn = types.SimpleNamespace(
        Linear8bitLt=strict_cls,
        Int8Params=fake_int8_params,
    )
    return types.SimpleNamespace(nn=fake_bnb_nn)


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


class Int8FlattenTest(unittest.TestCase):
    def test_linear_2d_3d_4d_shapes_parity_and_backward(self):
        import torch
        import torch.nn as nn

        strict_cls = _make_strict_2d3d_linear_class()
        flat_cls = _make_flattened_linear8bit_class(strict_cls)
        self.assertIs(_make_flattened_linear8bit_class(strict_cls), flat_cls)

        in_dim, out_dim = 8, 24
        for bs in (1, 2):
            for shape in ((bs, in_dim), (bs, 5, in_dim), (bs, 3, 4, in_dim)):
                torch.manual_seed(0)
                ref = nn.Linear(in_dim, out_dim, bias=True)
                ref.requires_grad_(False)
                q = flat_cls(in_dim, out_dim, bias=True, has_fp16_weights=False)
                q.weight = nn.Parameter(ref.weight.data.clone(), requires_grad=False)
                q.bias = nn.Parameter(ref.bias.data.clone(), requires_grad=False)
                self.assertIsInstance(q, strict_cls)
                self.assertIsInstance(q, nn.Linear)
                self.assertEqual(q.state.has_fp16_weights, False)

                # Exercise contiguous input and (for 4D) non-contiguous permuted input.
                variants = [False, True] if len(shape) == 4 else [False]
                for non_contig in variants:
                    if non_contig:
                        base_x = torch.randn(shape[0], shape[2], shape[1], shape[3])
                        x_ref = base_x.permute(0, 2, 1, 3).detach().requires_grad_(True)
                        x_q = base_x.permute(0, 2, 1, 3).detach().requires_grad_(True)
                        self.assertFalse(x_q.is_contiguous())
                    else:
                        base_x = torch.randn(*shape)
                        x_ref = base_x.clone().requires_grad_(True)
                        x_q = base_x.clone().requires_grad_(True)

                    if len(shape) == 4:
                        strict_direct = strict_cls(in_dim, out_dim, bias=True)
                        with self.assertRaisesRegex(ValueError, "Only two or three dimensional"):
                            strict_direct(x_q)

                    y_ref = ref(x_ref)
                    y_q = q(x_q)
                    expected_shape = (*shape[:-1], out_dim)
                    self.assertEqual(tuple(y_q.shape), expected_shape)
                    torch.testing.assert_close(y_q, y_ref)

                    y_ref.sum().backward()
                    y_q.sum().backward()
                    self.assertIsNotNone(x_q.grad)
                    self.assertEqual(tuple(x_q.grad.shape), shape)
                    self.assertTrue(x_q.grad.isfinite().all())
                    torch.testing.assert_close(x_q.grad, x_ref.grad)
                    self.assertIsNone(q.weight.grad)
                    self.assertIsNone(q.bias.grad)

        # Invalid 1D input is not silently altered.
        q1 = flat_cls(in_dim, out_dim, bias=False)
        with self.assertRaisesRegex(ValueError, "Only two or three dimensional"):
            q1(torch.randn(in_dim))

    def test_peft_lora_2d_3d_4d_and_frozen_weights(self):
        import torch
        import torch.nn as nn
        from peft import LoraConfig, inject_adapter_in_model

        strict_cls = _make_strict_2d3d_linear_class()
        fake_bnb = _make_fake_bnb_module(strict_cls)
        in_dim, out_dim = 8, 24

        for bs in (1, 2):
            for shape in ((bs, in_dim), (bs, 5, in_dim), (bs, 3, 4, in_dim)):
                torch.manual_seed(7)
                fp32_wrap = nn.ModuleDict({"proj": nn.Linear(in_dim, out_dim, bias=True)})
                fp32_wrap.requires_grad_(False)
                q_wrap = copy.deepcopy(fp32_wrap)

                with mock.patch.dict(sys.modules, {"bitsandbytes": fake_bnb}):
                    replaced = _quantize_linear_layers_int8(q_wrap)
                self.assertEqual(replaced, 1)
                self.assertIsInstance(q_wrap["proj"], strict_cls)
                self.assertEqual(
                    [k for k, _ in q_wrap.named_parameters()],
                    [k for k, _ in fp32_wrap.named_parameters()],
                )

                lora_cfg = LoraConfig(
                    r=4, lora_alpha=4, lora_dropout=0.0, bias="none", target_modules=["proj"]
                )
                torch.manual_seed(0)
                inject_adapter_in_model(lora_cfg, fp32_wrap)
                torch.manual_seed(0)
                inject_adapter_in_model(lora_cfg, q_wrap)

                self.assertEqual(
                    [k for k, _ in q_wrap.named_parameters()],
                    [k for k, _ in fp32_wrap.named_parameters()],
                )
                q_frozen = [(p, p._version) for p in q_wrap.parameters() if not p.requires_grad]
                q_train = {k: p for k, p in q_wrap.named_parameters() if p.requires_grad}
                fp_train = {k: p for k, p in fp32_wrap.named_parameters() if p.requires_grad}
                self.assertEqual(set(q_train.keys()), set(fp_train.keys()))
                self.assertTrue(any(".lora_A." in k for k in q_train))
                self.assertTrue(any(".lora_B." in k for k in q_train))

                base_x = torch.randn(*shape)
                x_fp = base_x.clone().requires_grad_(True)
                x_q = base_x.clone().requires_grad_(True)
                y_fp = fp32_wrap["proj"](x_fp)
                y_q = q_wrap["proj"](x_q)
                self.assertEqual(tuple(y_q.shape), (*shape[:-1], out_dim))
                torch.testing.assert_close(y_q, y_fp)

                y_fp.square().mean().backward()
                y_q.square().mean().backward()
                torch.testing.assert_close(x_q.grad, x_fp.grad)
                for k in q_train:
                    self.assertIsNotNone(q_train[k].grad)
                    self.assertTrue(q_train[k].grad.isfinite().all())
                    torch.testing.assert_close(q_train[k].grad, fp_train[k].grad)
                self.assertTrue(all(p.grad is None and p._version == old for p, old in q_frozen))

    def test_sam_encoder_48_layers_quantized_and_two_steps(self):
        import torch
        from peft import LoraConfig, inject_adapter_in_model
        from segment_anything.modeling.image_encoder import ImageEncoderViT

        strict_cls = _make_strict_2d3d_linear_class()
        fake_bnb = _make_fake_bnb_module(strict_cls)

        torch.manual_seed(0)
        fp32_enc = ImageEncoderViT(
            img_size=32,
            patch_size=8,
            in_chans=3,
            embed_dim=16,
            depth=12,
            num_heads=4,
            mlp_ratio=2.0,
            out_chans=8,
            qkv_bias=True,
            use_rel_pos=False,
            window_size=2,
            global_attn_indexes=(2, 5, 8, 11),
        )
        fp32_enc.requires_grad_(False)
        q_enc = copy.deepcopy(fp32_enc)

        with mock.patch.dict(sys.modules, {"bitsandbytes": fake_bnb}):
            replaced = _quantize_linear_layers_int8(q_enc)
        self.assertEqual(replaced, 48)
        self.assertEqual(
            [k for k, _ in q_enc.named_parameters()],
            [k for k, _ in fp32_enc.named_parameters()],
        )

        lora_cfg = LoraConfig(
            r=4, lora_alpha=4, lora_dropout=0.0, bias="none", target_modules=["blocks.11.attn.qkv"]
        )
        torch.manual_seed(0)
        inject_adapter_in_model(lora_cfg, fp32_enc)
        torch.manual_seed(0)
        inject_adapter_in_model(lora_cfg, q_enc)

        self.assertEqual(
            [k for k, _ in q_enc.named_parameters()],
            [k for k, _ in fp32_enc.named_parameters()],
        )
        q_train = {k: p for k, p in q_enc.named_parameters() if p.requires_grad}
        q_frozen = [(p, p._version) for p in q_enc.parameters() if not p.requires_grad]
        self.assertEqual(
            sorted(q_train.keys()),
            [
                "blocks.11.attn.qkv.lora_A.default.weight",
                "blocks.11.attn.qkv.lora_B.default.weight",
            ],
        )

        for bs in (1, 2):
            enc_fp = copy.deepcopy(fp32_enc)
            enc_q = copy.deepcopy(q_enc)
            t_q = {k: p for k, p in enc_q.named_parameters() if p.requires_grad}
            frozen_q = [(p, p._version) for p in enc_q.parameters() if not p.requires_grad]
            opt = torch.optim.AdamW(t_q.values(), lr=1e-2, weight_decay=0.0)

            torch.manual_seed(10 + bs)
            inp = torch.randn(bs, 3, 32, 32)
            out_fp = enc_fp(inp)
            for step in (1, 2):
                opt.zero_grad(set_to_none=True)
                out_q = enc_q(inp)
                self.assertEqual(tuple(out_q.shape), (bs, 8, 4, 4))
                if step == 1:
                    torch.testing.assert_close(out_q, out_fp)
                loss = out_q.square().mean()
                loss.backward()
                a_grad = t_q["blocks.11.attn.qkv.lora_A.default.weight"].grad
                b_grad = t_q["blocks.11.attn.qkv.lora_B.default.weight"].grad
                self.assertIsNotNone(a_grad)
                self.assertIsNotNone(b_grad)
                self.assertTrue(a_grad.isfinite().all() and b_grad.isfinite().all())
                if step == 1:
                    self.assertEqual(a_grad.abs().sum().item(), 0.0)
                    self.assertGreater(b_grad.abs().sum().item(), 0.0)
                else:
                    self.assertGreater(a_grad.abs().sum().item(), 0.0)
                    self.assertGreater(b_grad.abs().sum().item(), 0.0)
                before = {k: p.detach().clone() for k, p in t_q.items()}
                opt.step()
                self.assertFalse(torch.equal(before["blocks.11.attn.qkv.lora_B.default.weight"],
                                             t_q["blocks.11.attn.qkv.lora_B.default.weight"]))
                if step == 2:
                    self.assertFalse(torch.equal(before["blocks.11.attn.qkv.lora_A.default.weight"],
                                                 t_q["blocks.11.attn.qkv.lora_A.default.weight"]))
            self.assertTrue(all(p.grad is None and p._version == old for p, old in frozen_q))
