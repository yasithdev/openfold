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

// modified from fastfold/model/fastnn/kernel/cuda_native/csrc/softmax_cuda.cpp

#include <torch/extension.h>

#ifdef WITH_CUDA
void attn_softmax_inplace_forward_(at::Tensor, long long, int);
void attn_softmax_inplace_backward_(
    at::Tensor, at::Tensor, at::Tensor, long long, int, int);
#endif
void attn_softmax_inplace_forward_aten_(at::Tensor, long long, int);
void attn_softmax_inplace_backward_aten_(
    at::Tensor, at::Tensor, at::Tensor, long long, int, int);


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward_", [](at::Tensor input, long long rows, int cols) {
#ifdef WITH_CUDA
        if (input.is_cuda())
            return attn_softmax_inplace_forward_(input, rows, cols);
#endif
        attn_softmax_inplace_forward_aten_(input, rows, cols);
    }, "Softmax forward (in-place)");

    m.def("backward_", [](at::Tensor output, at::Tensor d_ov, at::Tensor values,
                          long long rows, int cols_output, int cols_values) {
#ifdef WITH_CUDA
        if (output.is_cuda())
            return attn_softmax_inplace_backward_(
                output, d_ov, values, rows, cols_output, cols_values);
#endif
        attn_softmax_inplace_backward_aten_(
            output, d_ov, values, rows, cols_output, cols_values);
    }, "Softmax backward (in-place)");
}
