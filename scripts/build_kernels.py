#!/usr/bin/env python3
"""Pre-build the fused attention kernel, so the first run doesn't pay for it.

Set TORCH_EXTENSIONS_DIR to control where the build is cached.
"""
import torch

from openfold.utils.kernel.attention_core import load_attn_core_inplace_cuda

if __name__ == "__main__":
    module = load_attn_core_inplace_cuda()
    print(f"built {module.__name__} -> {getattr(module, '__file__', '<builtin>')}")
    print(f"cuda available: {torch.cuda.is_available()} | torch cuda: {torch.version.cuda}")
