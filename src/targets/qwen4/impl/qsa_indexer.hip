// Qwen4 QSA token indexer: mean-pool key blocks, k-norm, RoPE, relu-score top-k block selection.
#include "qsa_indexer.h"

#include "core/device.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::targets::qwen4::detail {
namespace {

constexpr int kThreads = 128; // power of two for the tree reduction; covers index head dims <= 256
constexpr int kMaxDim  = 256;
constexpr int kMaxTopK = 64;

__device__ __forceinline__ float bf16_round(float x) {
    return static_cast<float>(hip_bfloat16(x));
}

__global__ __launch_bounds__(kThreads) void qsa_indexer_kernel(
    const hip_bfloat16* __restrict__ q, const hip_bfloat16* __restrict__ keys,
    const hip_bfloat16* __restrict__ k_norm, const std::int32_t* __restrict__ qpos, int head_dim,
    int n_heads, int Tkv, int Tq, float eps, float theta, int rotary_dim, int ratio, int block_topk,
    int max_sel, std::int32_t* __restrict__ selected) {
    const int qidx = static_cast<int>(blockIdx.x);
    if (qidx >= Tq) { return; }
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ float s_pooled[kMaxDim];
    __shared__ float s_red[kThreads];
    __shared__ int s_selidx[kMaxTopK];
    __shared__ float s_selscore[kMaxTopK];
    __shared__ int s_nsel;

    const int p            = qpos[qidx];
    const int visible      = p + 1; // contiguous causal: query sees keys 0..p
    const int num_complete = visible / ratio;
    const int nsel         = num_complete < block_topk ? num_complete : block_topk;
    if (tid == 0) { s_nsel = 0; }
    __syncthreads();

    const int half = rotary_dim / 2;
    for (int b = 0; b < num_complete; ++b) {
        const int g0 = b * ratio; // group-start token == group-start position
        // Mean-pool the ratio keys of this block, rounded to BF16.
        for (int d = tid; d < head_dim; d += kThreads) {
            float acc = 0.0F;
            for (int t = 0; t < ratio; ++t) {
                acc += static_cast<float>(keys[d + static_cast<std::int64_t>(g0 + t) * head_dim]);
            }
            s_pooled[d] = bf16_round(acc / static_cast<float>(ratio));
        }
        __syncthreads();
        // k_layernorm: RMS over head_dim, unit-offset gain (1 + w), BF16 rounded.
        float local = 0.0F;
        for (int d = tid; d < head_dim; d += kThreads) { local += s_pooled[d] * s_pooled[d]; }
        s_red[tid] = local;
        __syncthreads();
        for (int off = kThreads / 2; off > 0; off >>= 1) {
            if (tid < off) { s_red[tid] += s_red[tid + off]; }
            __syncthreads();
        }
        const float inv = rsqrtf(s_red[0] / static_cast<float>(head_dim) + eps);
        __syncthreads();
        for (int d = tid; d < head_dim; d += kThreads) {
            s_pooled[d] = bf16_round(s_pooled[d] * inv * (1.0F + static_cast<float>(k_norm[d])));
        }
        __syncthreads();
        // Split-half NeoX RoPE on the first rotary_dim dims at the group-start position.
        for (int i = tid; i < half; i += kThreads) {
            const float freq = powf(theta, -2.0F * static_cast<float>(i) / rotary_dim);
            float sine = 0.0F, cosine = 0.0F;
            sincosf(static_cast<float>(g0) * freq, &sine, &cosine);
            const float x0   = s_pooled[i];
            const float x1   = s_pooled[i + half];
            s_pooled[i]      = x0 * cosine - x1 * sine;
            s_pooled[i + half] = x1 * cosine + x0 * sine;
        }
        __syncthreads();
        // score = sum_h relu(q_h . pooled) / sqrt(head_dim)
        float score_acc = 0.0F;
        for (int h = 0; h < n_heads; ++h) {
            const hip_bfloat16* qh =
                q + (static_cast<std::int64_t>(qidx) * n_heads + h) * head_dim;
            float dot = 0.0F;
            for (int d = tid; d < head_dim; d += kThreads) {
                dot += static_cast<float>(qh[d]) * s_pooled[d];
            }
            s_red[tid] = dot;
            __syncthreads();
            for (int off = kThreads / 2; off > 0; off >>= 1) {
                if (tid < off) { s_red[tid] += s_red[tid + off]; }
                __syncthreads();
            }
            if (tid == 0) { score_acc += s_red[0] > 0.0F ? s_red[0] : 0.0F; }
            __syncthreads();
        }
        if (tid == 0) {
            const float score = score_acc / sqrtf(static_cast<float>(head_dim));
            if (s_nsel < nsel) {
                s_selidx[s_nsel]   = b;
                s_selscore[s_nsel] = score;
                ++s_nsel;
            } else if (nsel > 0) {
                int mi    = 0;
                float mv  = s_selscore[0];
                for (int j = 1; j < nsel; ++j) {
                    if (s_selscore[j] < mv) {
                        mv = s_selscore[j];
                        mi = j;
                    }
                }
                if (score > mv) {
                    s_selscore[mi] = score;
                    s_selidx[mi]   = b;
                }
            }
        }
        __syncthreads();
    }
    // Sort the selected block indices ascending so expanded tokens come out ordered.
    if (tid == 0) {
        for (int i = 0; i < s_nsel; ++i) {
            for (int j = i + 1; j < s_nsel; ++j) {
                if (s_selidx[j] < s_selidx[i]) {
                    const int ti     = s_selidx[i];
                    s_selidx[i]      = s_selidx[j];
                    s_selidx[j]      = ti;
                    const float ts   = s_selscore[i];
                    s_selscore[i]    = s_selscore[j];
                    s_selscore[j]    = ts;
                }
            }
        }
    }
    __syncthreads();
    std::int32_t* out = selected + static_cast<std::int64_t>(qidx) * max_sel;
    for (int i = tid; i < max_sel; i += kThreads) { out[i] = -1; }
    __syncthreads();
    if (tid == 0) {
        int w = 0;
        for (int i = 0; i < s_nsel; ++i) {
            const int base = s_selidx[i] * ratio;
            for (int t = 0; t < ratio; ++t) { out[w++] = base + t; }
        }
        for (int t = num_complete * ratio; t <= p && t < Tkv; ++t) { out[w++] = t; }
    }
}

} // namespace

std::size_t qsa_indexer_cache_bytes(std::int64_t context_tokens, int qsa_layers,
                                    int index_head_dim) noexcept {
    if (context_tokens <= 0 || qsa_layers <= 0 || index_head_dim <= 0) { return 0; }
    return static_cast<std::size_t>(context_tokens) * static_cast<std::size_t>(qsa_layers) *
           static_cast<std::size_t>(index_head_dim) * sizeof(hip_bfloat16);
}

void qsa_indexer_select(const Tensor& q, const Tensor& keys, const Tensor& k_norm,
                        const Tensor& qpos, float eps, float theta, int rotary_dim,
                        int compress_ratio, int block_topk, Tensor& selected, hipStream_t stream) {
    const int head_dim = q.ne[0];
    const int n_heads  = q.ne[1];
    const int Tq       = q.ne[2];
    const int Tkv      = keys.ne[1];
    const int max_sel  = block_topk * compress_ratio + (compress_ratio - 1);
    const bool shapes_ok =
        q.dtype == DType::BF16 && keys.dtype == DType::BF16 && k_norm.dtype == DType::BF16 &&
        qpos.dtype == DType::I32 && selected.dtype == DType::I32 && q.is_contiguous() &&
        keys.is_contiguous() && k_norm.is_contiguous() && qpos.is_contiguous() &&
        selected.is_contiguous() && q.data != nullptr && keys.data != nullptr &&
        k_norm.data != nullptr && qpos.data != nullptr && selected.data != nullptr &&
        keys.ne[0] == head_dim && k_norm.ne[0] == head_dim && k_norm.ne[1] == 1 &&
        qpos.ne[0] == Tq && qpos.ne[1] == 1 && selected.ne[0] == max_sel && selected.ne[1] == Tq;
    if (!shapes_ok || head_dim <= 0 || head_dim > kMaxDim || n_heads <= 0 || Tq <= 0 || Tkv <= 0 ||
        compress_ratio <= 0 || block_topk <= 0 || block_topk > kMaxTopK || (rotary_dim & 1) != 0 ||
        rotary_dim < 0 || rotary_dim > head_dim || !(eps > 0.0F) || !(theta > 0.0F)) {
        throw std::invalid_argument("qsa_indexer_select: invalid tensors or scalars");
    }
    qsa_indexer_kernel<<<static_cast<unsigned>(Tq), kThreads, 0, stream>>>(
        static_cast<const hip_bfloat16*>(q.data), static_cast<const hip_bfloat16*>(keys.data),
        static_cast<const hip_bfloat16*>(k_norm.data), static_cast<const std::int32_t*>(qpos.data),
        head_dim, n_heads, Tkv, Tq, eps, theta, rotary_dim, compress_ratio, block_topk, max_sel,
        static_cast<std::int32_t*>(selected.data));
    HIP_CHECK(hipGetLastError());
}

} // namespace ninfer::targets::qwen4::detail
