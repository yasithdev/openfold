// Copyright 2021 AlQuraishi Laboratory
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Backend-agnostic in-place attention softmax mirroring softmax_cuda_kernel.cu,
// built from ATen ops so it runs wherever torch does (CPU, MPS, ...).

#include <torch/extension.h>

void attn_softmax_inplace_forward_aten_(
    at::Tensor input,
    long long rows, int cols
)
{
    auto view = input.view({rows, cols});
    view.copy_(at::softmax(view, -1));
};

void attn_softmax_inplace_backward_aten_(
    at::Tensor output,
    at::Tensor d_ov,
    at::Tensor values,
    long long rows,
    int cols_output,
    int cols_values
)
{
    // The kernel treats `values` as one [cols_output, cols_values] leaf per
    // cols_output rows of `output`, i.e. square attention matrices.
    auto y = output.view({-1, cols_output, cols_output});
    auto dov = d_ov.view({-1, cols_output, cols_values});
    auto v = values.view({-1, cols_output, cols_values});

    // accumulate in fp32, as the CUDA kernel does
    auto y_f = y.to(at::kFloat);
    auto dy = at::matmul(dov.to(at::kFloat), v.to(at::kFloat).transpose(-1, -2));
    auto row_sum = (y_f * dy).sum(-1, /*keepdim=*/true);

    y.copy_(((dy - row_sum) * y_f).to(y.scalar_type()));
};
