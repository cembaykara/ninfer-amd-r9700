#include "hyper_connection.h"

#include "config.h"
#include "core/device.h"

#include <hip/hip_bfloat16.h>

#include <stdexcept>

namespace ninfer::targets::qwen4::detail {
namespace {

constexpr int kHidden  = HyperConnectionConfig::hidden;   // 2048
constexpr int kCount   = HyperConnectionConfig::count;    // 4
constexpr int kLowrank = HyperConnectionConfig::lowrank;  // 256
constexpr int kHc      = HyperConnectionConfig::hc_hidden; // 8192

[[nodiscard]] bool exact_bf16(const Tensor& t, std::int32_t r, std::int32_t c) noexcept {
    if (t.data == nullptr || t.dtype != DType::BF16 || t.ne[0] != r || t.ne[1] != c ||
        t.ne[2] != 1 || t.ne[3] != 1) {
        return false;
    }
    return t.nb[0] == 2 && t.nb[1] == 2 * r;
}

[[nodiscard]] bool exact_bf16_vec(const Tensor& t, std::int32_t n) noexcept {
    return exact_bf16(t, n, 1);
}

__global__ void hc_grouped_rmsnorm_kernel(const hip_bfloat16* in, const hip_bfloat16* weight,
                                          hip_bfloat16* out, int groups, int group_size,
                                          float eps) {
    const int t = blockIdx.x;
    const int g = blockIdx.y;
    const int base = t * (groups * group_size) + g * group_size;
    float ss = 0.f;
    for (int j = 0; j < group_size; ++j) {
        const float v = static_cast<float>(in[base + j]);
        ss += v * v;
    }
    const float scale = rsqrtf(ss / static_cast<float>(group_size) + eps);
    for (int j = 0; j < group_size; ++j) {
        const float v = static_cast<float>(in[base + j]);
        const float w = static_cast<float>(weight[g * group_size + j]);
        out[base + j] = hip_bfloat16(v * scale * (1.f + w));
    }
}

__global__ void hc_gemm_kernel(const hip_bfloat16* a, const hip_bfloat16* b, hip_bfloat16* c,
                               int out_dim, int in_dim) {
    const int o = blockIdx.x;
    const int t = blockIdx.y;
    float acc = 0.f;
    for (int i = 0; i < in_dim; ++i) {
        acc += static_cast<float>(a[o + i * out_dim]) * static_cast<float>(b[i + t * in_dim]);
    }
    c[o + t * out_dim] = hip_bfloat16(acc);
}

__global__ void hc_silu_scale_kernel(const hip_bfloat16* in, hip_bfloat16* out, long n,
                                     float count) {
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    const float x = static_cast<float>(in[i]) / count;
    out[i] = hip_bfloat16(x / (1.f + expf(-x)));
}

__global__ void hc_sigmoid_kernel(const hip_bfloat16* in, hip_bfloat16* out, long n) {
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    const float x = static_cast<float>(in[i]);
    out[i] = hip_bfloat16(1.f / (1.f + expf(-x)));
}

__global__ void hc_inject_scale_kernel(const hip_bfloat16* in, hip_bfloat16* out, long n,
                                       float count) {
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    const float x = static_cast<float>(in[i]) / count;
    out[i] = hip_bfloat16(2.f / (1.f + expf(-x)));
}

__global__ void hc_stream_mean_kernel(const hip_bfloat16* w, const hip_bfloat16* normed,
                                      hip_bfloat16* mixed, int hidden, int count) {
    const int j = blockIdx.x;
    const int t = blockIdx.y;
    float acc = 0.f;
    for (int s = 0; s < count; ++s) {
        const int idx = (s * hidden + j) + t * (count * hidden);
        acc += static_cast<float>(w[idx]) * static_cast<float>(normed[idx]);
    }
    mixed[j + t * hidden] = hip_bfloat16(acc / static_cast<float>(count));
}

__global__ void hc_writeback_kernel(const hip_bfloat16* hyper, const hip_bfloat16* block_out,
                                    const hip_bfloat16* injection, hip_bfloat16* out, int hidden,
                                    int count) {
    const int j = blockIdx.x;
    const int s = blockIdx.y;
    const int t = blockIdx.z;
    const int idx = (s * hidden + j) + t * (count * hidden);
    const float h   = static_cast<float>(hyper[idx]);
    const float b   = static_cast<float>(block_out[j + t * hidden]);
    const float inj = static_cast<float>(injection[s + t * count]);
    out[idx] = hip_bfloat16(h + b * inj);
}

constexpr int kBlock = 256;

[[nodiscard]] std::size_t plane_bytes(std::int32_t rows, std::uint32_t tokens) noexcept {
    return static_cast<std::size_t>(rows) * tokens * 2U;
}

[[nodiscard]] std::size_t align_up(std::size_t bytes, std::size_t alignment) noexcept {
    return (bytes + alignment - 1) & ~(alignment - 1);
}

} // namespace

void hc_grouped_rmsnorm(const Tensor& in, const Tensor& weight, float eps, Tensor& out,
                        hipStream_t stream) {
    const std::int32_t tokens = in.ne[1];
    if (tokens <= 0) { throw std::invalid_argument("hc_grouped_rmsnorm: T must be positive"); }
    if (!exact_bf16(in, kHc, tokens) || !exact_bf16_vec(weight, kHc) ||
        !exact_bf16(out, kHc, tokens)) {
        throw std::invalid_argument("hc_grouped_rmsnorm: bad shape");
    }
    dim3 grid(tokens, kCount);
    hc_grouped_rmsnorm_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<const hip_bfloat16*>(in.data), static_cast<const hip_bfloat16*>(weight.data),
        static_cast<hip_bfloat16*>(out.data), kCount, kHidden, eps);
}

void hc_gemm(const Tensor& a, const Tensor& b, Tensor& c, hipStream_t stream) {
    const std::int32_t out_dim = a.ne[0];
    const std::int32_t in_dim  = a.ne[1];
    const std::int32_t tokens  = b.ne[1];
    if (tokens <= 0) { throw std::invalid_argument("hc_gemm: T must be positive"); }
    if (b.ne[0] != in_dim || c.ne[0] != out_dim || c.ne[1] != tokens) {
        throw std::invalid_argument("hc_gemm: shape mismatch");
    }
    if (!exact_bf16(a, out_dim, in_dim) || !exact_bf16(b, in_dim, tokens) ||
        !exact_bf16(c, out_dim, tokens)) {
        throw std::invalid_argument("hc_gemm: bad shape");
    }
    dim3 grid(out_dim, tokens);
    hc_gemm_kernel<<<grid, 32, 0, stream>>>(static_cast<const hip_bfloat16*>(a.data),
                                            static_cast<const hip_bfloat16*>(b.data),
                                            static_cast<hip_bfloat16*>(c.data), out_dim, in_dim);
}

void hc_silu_scale(const Tensor& in, float count, Tensor& out, hipStream_t stream) {
    const long n = static_cast<long>(in.ne[0]) * in.ne[1];
    if (n <= 0) { throw std::invalid_argument("hc_silu_scale: empty"); }
    if (!exact_bf16(in, in.ne[0], in.ne[1]) || !exact_bf16(out, in.ne[0], in.ne[1])) {
        throw std::invalid_argument("hc_silu_scale: bad shape");
    }
    const long blocks = (n + kBlock - 1) / kBlock;
    hc_silu_scale_kernel<<<blocks, kBlock, 0, stream>>>(
        static_cast<const hip_bfloat16*>(in.data), static_cast<hip_bfloat16*>(out.data), n, count);
}

void hc_inject_scale(const Tensor& in, float count, Tensor& out, hipStream_t stream) {
    const long n = static_cast<long>(in.ne[0]) * in.ne[1];
    if (n <= 0) { throw std::invalid_argument("hc_inject_scale: empty"); }
    if (!exact_bf16(in, in.ne[0], in.ne[1]) || !exact_bf16(out, in.ne[0], in.ne[1])) {
        throw std::invalid_argument("hc_inject_scale: bad shape");
    }
    const long blocks = (n + kBlock - 1) / kBlock;
    hc_inject_scale_kernel<<<blocks, kBlock, 0, stream>>>(
        static_cast<const hip_bfloat16*>(in.data), static_cast<hip_bfloat16*>(out.data), n, count);
}

void hc_sigmoid(const Tensor& in, Tensor& out, hipStream_t stream) {
    const long n = static_cast<long>(in.ne[0]) * in.ne[1];
    if (n <= 0) { throw std::invalid_argument("hc_sigmoid: empty"); }
    if (!exact_bf16(in, in.ne[0], in.ne[1]) || !exact_bf16(out, in.ne[0], in.ne[1])) {
        throw std::invalid_argument("hc_sigmoid: bad shape");
    }
    const long blocks = (n + kBlock - 1) / kBlock;
    hc_sigmoid_kernel<<<blocks, kBlock, 0, stream>>>(static_cast<const hip_bfloat16*>(in.data),
                                                    static_cast<hip_bfloat16*>(out.data), n);
}

void hc_stream_mean(const Tensor& w, const Tensor& normed, Tensor& mixed, hipStream_t stream) {
    const std::int32_t tokens = w.ne[1];
    if (tokens <= 0) { throw std::invalid_argument("hc_stream_mean: T must be positive"); }
    if (!exact_bf16(w, kHc, tokens) || !exact_bf16(normed, kHc, tokens) ||
        !exact_bf16(mixed, kHidden, tokens)) {
        throw std::invalid_argument("hc_stream_mean: bad shape");
    }
    dim3 grid(kHidden, tokens);
    hc_stream_mean_kernel<<<grid, 32, 0, stream>>>(
        static_cast<const hip_bfloat16*>(w.data), static_cast<const hip_bfloat16*>(normed.data),
        static_cast<hip_bfloat16*>(mixed.data), kHidden, kCount);
}

void hc_writeback(const Tensor& hyper, const Tensor& block_out, const Tensor& injection,
                  Tensor& out, hipStream_t stream) {
    const std::int32_t tokens = hyper.ne[1];
    if (tokens <= 0) { throw std::invalid_argument("hc_writeback: T must be positive"); }
    if (!exact_bf16(hyper, kHc, tokens) || !exact_bf16(block_out, kHidden, tokens) ||
        !exact_bf16(injection, kCount, tokens) || !exact_bf16(out, kHc, tokens)) {
        throw std::invalid_argument("hc_writeback: bad shape");
    }
    dim3 grid(kHidden, kCount, tokens);
    hc_writeback_kernel<<<grid, 32, 0, stream>>>(
        static_cast<const hip_bfloat16*>(hyper.data),
        static_cast<const hip_bfloat16*>(block_out.data),
        static_cast<const hip_bfloat16*>(injection.data), static_cast<hip_bfloat16*>(out.data),
        kHidden, kCount);
}

std::size_t hc_gated_residual_workspace_bytes(std::uint32_t tokens, bool with_injection) noexcept {
    std::size_t bytes = plane_bytes(kHc, tokens) + plane_bytes(kLowrank, tokens) +
                        plane_bytes(kHc, tokens);
    if (with_injection) { bytes += plane_bytes(kCount, tokens); }
    return align_up(bytes, 256U);
}

void hc_gated_residual(const Tensor& hyper_input, const HcGatedResidualWeights& weights,
                       float eps, Tensor& mixed_input, Tensor* injection, void* workspace,
                       std::size_t workspace_bytes, hipStream_t stream) {
    const std::int32_t tokens = hyper_input.ne[1];
    if (tokens <= 0) { throw std::invalid_argument("hc_gated_residual: T must be positive"); }
    if (weights.hc_norm == nullptr || weights.mix_down == nullptr || weights.mix_up == nullptr ||
        workspace == nullptr) {
        throw std::invalid_argument("hc_gated_residual: missing operand");
    }
    const bool with_injection = weights.block_inject != nullptr;
    if (with_injection && injection == nullptr) {
        throw std::invalid_argument("hc_gated_residual: injection output required");
    }
    if (!exact_bf16(hyper_input, kHc, tokens) || !exact_bf16_vec(*weights.hc_norm, kHc) ||
        !exact_bf16(*weights.mix_down, kLowrank, kHc) ||
        !exact_bf16(*weights.mix_up, kHc, kLowrank) ||
        !exact_bf16(mixed_input, kHidden, tokens)) {
        throw std::invalid_argument("hc_gated_residual: bad shape");
    }
    if (with_injection) {
        if (!exact_bf16(*weights.block_inject, kCount, kHc) ||
            !exact_bf16(*injection, kCount, tokens)) {
            throw std::invalid_argument("hc_gated_residual: bad inject shape");
        }
    }
    const std::size_t required = hc_gated_residual_workspace_bytes(tokens, with_injection);
    if (workspace_bytes < required) {
        throw std::invalid_argument("hc_gated_residual: workspace too small");
    }
    // Carve the scratch planes: normed [8192,T], down [256,T], up [8192,T], inject [4,T].
    std::size_t offset = 0;
    auto plane = [&](std::int32_t rows) {
        hip_bfloat16* p = reinterpret_cast<hip_bfloat16*>(static_cast<std::uint8_t*>(workspace) + offset);
        offset += align_up(plane_bytes(rows, tokens), 256U);
        return p;
    };
    hip_bfloat16* normed    = plane(kHc);
    hip_bfloat16* down_out  = plane(kLowrank);
    hip_bfloat16* up_out    = plane(kHc);
    hip_bfloat16* inject_out = nullptr;
    if (with_injection) { inject_out = plane(kCount); }

    Tensor normed_t(normed, DType::BF16, {kHc, tokens});
    Tensor down_t(down_out, DType::BF16, {kLowrank, tokens});
    Tensor up_t(up_out, DType::BF16, {kHc, tokens});
    Tensor inject_t(inject_out, DType::BF16, {kCount, tokens});

    hc_grouped_rmsnorm(hyper_input, *weights.hc_norm, eps, normed_t, stream);
    hc_gemm(*weights.mix_down, normed_t, down_t, stream);
    hc_silu_scale(down_t, static_cast<float>(kCount), down_t, stream);
    hc_gemm(*weights.mix_up, down_t, up_t, stream);
    // up_out is the sigmoid gate; the stream mean consumes it as the per-feature weight.
    hc_sigmoid(up_t, up_t, stream);
    hc_stream_mean(up_t, normed_t, mixed_input, stream);
    if (with_injection) {
        hc_gemm(*weights.block_inject, normed_t, inject_t, stream);
        hc_inject_scale(inject_t, static_cast<float>(kCount), inject_t, stream);
        *injection = inject_t;
    }
}

} // namespace ninfer::targets::qwen4::detail
