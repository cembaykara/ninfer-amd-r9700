#pragma once

// Qwen4 hyper-connection (GatedResidual) target-private leaves.
//
// The Qwen4 text model keeps 4 residual streams of `hidden` (hc_count = 4) instead of one.
// Each decoder sub-block (attention, MLP) is fed a single combined input produced by a
// GatedResidual, and the block output is written back to every stream scaled by per-stream
// injection weights. A top-level mixer (use_combine = false) collapses the 4 streams to one
// before the output head. The token embedding is expanded to the 4 streams at the input
// (HF: embed.repeat(1,1,4)).
//
// All tensors are contiguous BF16, features-major: a [R, T] tensor stores element (r, t) at
// data + r + t*R. Weight matrices are stored [out, in] the same way.

#include "core/tensor.h"

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::targets::qwen4::detail {

// The four GatedResidual weight planes. `block_inject` is null for the top-level mixer
// (use_combine = false), which has no injection weights.
struct HcGatedResidualWeights {
    const Tensor* hc_norm      = nullptr; // [8192] BF16, grouped-RMSNorm (1+w) gain
    const Tensor* mix_down     = nullptr; // [256, 8192] BF16
    const Tensor* mix_up       = nullptr; // [8192, 256] BF16
    const Tensor* block_inject = nullptr; // [4, 8192] BF16, nullable
};

// Grouped RMSNorm of `in` [8192, T] into `out` [8192, T]: 4 groups of 2048, each normalized
// by its own mean square, scaled by (1 + weight). FP32 accumulate.
void hc_grouped_rmsnorm(const Tensor& in, const Tensor& weight, float eps, Tensor& out,
                        hipStream_t stream);

// Small BF16 GEMM with FP32 accumulate: c[out, T] = a[out, in] @ b[in, T].
void hc_gemm(const Tensor& a, const Tensor& b, Tensor& c, hipStream_t stream);

// silu(x / count), elementwise BF16.
void hc_silu_scale(const Tensor& in, float count, Tensor& out, hipStream_t stream);

// sigmoid(x), elementwise BF16 (the up-gate activation).
void hc_sigmoid(const Tensor& in, Tensor& out, hipStream_t stream);

// 2 * sigmoid(x / count), elementwise BF16 (the block_inject activation).
void hc_inject_scale(const Tensor& in, float count, Tensor& out, hipStream_t stream);

// Weighted per-stream mean: mixed[j, t] = mean over the 4 streams of
// w[s*2048 + j, t] * normed[s*2048 + j, t]. w/normed are [8192, T]; mixed is [2048, T].
void hc_stream_mean(const Tensor& w, const Tensor& normed, Tensor& mixed, hipStream_t stream);

// Post-block write-back: out[s*2048 + j, t] = hyper[s*2048 + j, t]
//   + block_out[j, t] * injection[s, t].
// hyper/out are [8192, T]; block_out is [2048, T]; injection is [4, T].
void hc_writeback(const Tensor& hyper, const Tensor& block_out, const Tensor& injection,
                  Tensor& out, hipStream_t stream);

// Full GatedResidual: grouped RMSNorm of hyper_input, the low-rank mix (down -> silu/count ->
// up -> sigmoid -> weighted stream mean) into mixed_input [2048, T], and (when
// weights.block_inject is set) the injection weights [4, T] (2*sigmoid(block_inject(normed)/4)).
// `workspace` must hold hc_gated_residual_workspace_bytes(tokens) bytes.
void hc_gated_residual(const Tensor& hyper_input, const HcGatedResidualWeights& weights,
                       float eps, Tensor& mixed_input, Tensor* injection, void* workspace,
                       std::size_t workspace_bytes, hipStream_t stream);

// Exact scratch for one hc_gated_residual call at `tokens`: the normed [8192,T], down [256,T],
// up [8192,T] and (when injecting) [4,T] BF16 planes.
[[nodiscard]] std::size_t hc_gated_residual_workspace_bytes(std::uint32_t tokens,
                                                            bool with_injection) noexcept;

} // namespace ninfer::targets::qwen4::detail
