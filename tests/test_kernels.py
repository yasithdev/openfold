#!/usr/bin/env python
# -*- coding: utf-8 -*-
import torch
import unittest

from openfold.model.primitives import _attention
from openfold.utils.kernel.attention_core import attention_core
from tests.config import consts


def available_devices():
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    if torch.backends.mps.is_available():
        devices.append("mps")
    return devices


class TestAttentionCore(unittest.TestCase):
    def _inputs(self, device, dtype=torch.float32, requires_grad=False):
        n_res = consts.n_res
        h = consts.n_heads_extra_msa
        n_seq = consts.n_extra
        c = consts.c_e

        shape = [n_seq, h, n_res, c]
        q, k, v = (
            torch.rand(shape, dtype=dtype, device=device, requires_grad=requires_grad)
            for _ in range(3)
        )
        mask = torch.randint(0, 2, [n_seq, n_res], device=device)
        mask_bias = (1e9 * mask - 1)[..., None, None, :].to(dtype)

        return q, k, v, mask_bias

    def test_attention_core_forward(self):
        for device in available_devices():
            with self.subTest(device=device):
                q, k, v, mask_bias = self._inputs(device)

                out_repro = attention_core(q, k, v, mask_bias, None)
                out_gt = _attention(q, k, v, [mask_bias])
                out_sdpa = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask_bias, scale=1.0
                )

                for out in (out_repro, out_sdpa):
                    self.assertTrue(
                        torch.max(torch.abs(out - out_gt)) < consts.eps
                    )

    def test_attention_core_backward(self):
        for device in available_devices():
            with self.subTest(device=device):
                q, k, v, mask_bias = self._inputs(device, requires_grad=True)

                def clone(t):
                    t = t.clone()
                    if (t.requires_grad):
                        t.retain_grad()
                    return t

                q_repro = clone(q)
                k_repro = clone(k)
                v_repro = clone(v)
                out_repro = attention_core(
                    q_repro, k_repro, v_repro, mask_bias, None
                )

                loss_repro = torch.mean(out_repro)
                loss_repro.backward()

                q_gt = clone(q)
                k_gt = clone(k)
                v_gt = clone(v)
                out_gt = _attention(
                    q_gt, k_gt, v_gt, [mask_bias]
                )

                loss_gt = torch.mean(out_gt)
                loss_gt.backward()

                pairs = zip([q_repro, k_repro, v_repro], [q_gt, k_gt, v_gt])
                for t_repro, t_gt in pairs:
                    self.assertTrue(
                        torch.max(torch.abs(t_repro.grad - t_gt.grad)) < consts.eps
                    )


if __name__ == '__main__':
    unittest.main()
