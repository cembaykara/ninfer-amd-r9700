// Qwen4 hyper-connection unit: 4-stream GatedResidual mix + post-block write-back, checked
// op-by-op against an independent host FP64 oracle with BF16 intermediate rounding.
#include "targets/qwen4/impl/config.h"
#include "targets/qwen4/impl/hyper_connection.h"

#include "core/device.h"
#include "core/tensor.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstring>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace hc = ninfer::targets::qwen4::detail;

namespace {

float prng(std::uint64_t seed) {
    std::uint64_t z = (seed += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    return (static_cast<float>(z >> 40) / static_cast<float>(1ULL << 24)) * 2.f - 1.f;
}

std::uint16_t f2bf16(float x) {
    std::uint32_t bits;
    std::memcpy(&bits, &x, 4);
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<std::uint16_t>(bits >> 16);
}

float bf16_round(float x) {
    std::uint32_t bits;
    std::memcpy(&bits, &x, 4);
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    bits &= 0xFFFF0000u;
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

double sig(double x) { return 1.0 / (1.0 + std::exp(-x)); }

void check_close(const char* what, const std::vector<float>& got, const std::vector<double>& want) {
    double max_rel = 0.0;
    for (std::size_t i = 0; i < want.size(); ++i) {
        const double g = got[i], w = want[i];
        const double rel = std::abs(g - w) / std::max(1.0, std::abs(w));
        if (rel > max_rel) { max_rel = rel; }
        if (rel > 2e-2) {
            throw std::runtime_error(std::string(what) + " mismatch at " + std::to_string(i) +
                                     ": got " + std::to_string(g) + " want " + std::to_string(w));
        }
    }
    std::cout << what << " max_rel=" << max_rel << "\n";
}

} // namespace

int main() {
    try {
        ninfer::DeviceContext device;
        const int T  = 3;
        const int H  = hc::HyperConnectionConfig::hidden;    // 2048
        const int C  = hc::HyperConnectionConfig::count;     // 4
        const int L  = hc::HyperConnectionConfig::lowrank;   // 256
        const int HC = hc::HyperConnectionConfig::hc_hidden; // 8192
        const float eps = 1e-6f;

        // Float source (oracle) + BF16 device images.
        std::vector<float> h_in_f(HC * T), h_norm_f(HC), h_down_f(L * HC), h_up_f(HC * L),
            h_inject_f(C * HC), h_block_f(H * T);
        for (int i = 0; i < HC * T; ++i) h_in_f[i] = prng(1000 + i);
        for (int i = 0; i < HC; ++i) h_norm_f[i] = prng(2000 + i) * 0.5f;
        for (int i = 0; i < L * HC; ++i) h_down_f[i] = prng(3000 + i) * 0.5f;
        for (int i = 0; i < HC * L; ++i) h_up_f[i] = prng(4000 + i) * 0.5f;
        for (int i = 0; i < C * HC; ++i) h_inject_f[i] = prng(5000 + i) * 0.5f;
        for (int i = 0; i < H * T; ++i) h_block_f[i] = prng(6000 + i);
        auto bf = [](std::vector<std::uint16_t>& dst, const std::vector<float>& src) {
            dst.resize(src.size());
            for (std::size_t i = 0; i < src.size(); ++i) dst[i] = f2bf16(src[i]);
        };
        std::vector<std::uint16_t> h_in, h_norm, h_down, h_up, h_inject, h_block;
        bf(h_in, h_in_f); bf(h_norm, h_norm_f); bf(h_down, h_down_f);
        bf(h_up, h_up_f); bf(h_inject, h_inject_f); bf(h_block, h_block_f);

        auto alloc = [](std::size_t bytes) {
            void* p = nullptr;
            HIP_CHECK(hipMalloc(&p, bytes));
            return p;
        };
        auto h2d = [](void* d, const std::vector<std::uint16_t>& h) {
            HIP_CHECK(hipMemcpy(d, h.data(), h.size() * 2, hipMemcpyHostToDevice));
        };
        void* d_in = alloc(HC * T * 2);   h2d(d_in, h_in);
        void* d_norm = alloc(HC * 2);     h2d(d_norm, h_norm);
        void* d_down = alloc(L * HC * 2); h2d(d_down, h_down);
        void* d_up = alloc(HC * L * 2);   h2d(d_up, h_up);
        void* d_inject = alloc(C * HC * 2); h2d(d_inject, h_inject);
        void* d_block = alloc(H * T * 2);  h2d(d_block, h_block);
        void* d_normed = alloc(HC * T * 2);
        void* d_downo = alloc(L * T * 2);
        void* d_upo = alloc(HC * T * 2);
        void* d_mixed = alloc(H * T * 2);
        void* d_inj = alloc(C * T * 2);
        void* d_out = alloc(HC * T * 2);

        ninfer::Tensor in_t(d_in, ninfer::DType::BF16, {HC, T});
        ninfer::Tensor norm_t(d_norm, ninfer::DType::BF16, {HC, 1});
        ninfer::Tensor down_t(d_down, ninfer::DType::BF16, {L, HC});
        ninfer::Tensor up_t(d_up, ninfer::DType::BF16, {HC, L});
        ninfer::Tensor inject_t(d_inject, ninfer::DType::BF16, {C, HC});
        ninfer::Tensor block_t(d_block, ninfer::DType::BF16, {H, T});
        ninfer::Tensor normed_t(d_normed, ninfer::DType::BF16, {HC, T});
        ninfer::Tensor downo_t(d_downo, ninfer::DType::BF16, {L, T});
        ninfer::Tensor upo_t(d_upo, ninfer::DType::BF16, {HC, T});
        ninfer::Tensor mixed_t(d_mixed, ninfer::DType::BF16, {H, T});
        ninfer::Tensor inj_t(d_inj, ninfer::DType::BF16, {C, T});
        ninfer::Tensor out_t(d_out, ninfer::DType::BF16, {HC, T});

        // ---- device ops, one at a time ----
        hc::hc_grouped_rmsnorm(in_t, norm_t, eps, normed_t, device.stream);
        hc::hc_gemm(down_t, normed_t, downo_t, device.stream);
        hc::hc_silu_scale(downo_t, static_cast<float>(C), downo_t, device.stream);
        hc::hc_gemm(up_t, downo_t, upo_t, device.stream);
        hc::hc_sigmoid(upo_t, upo_t, device.stream);
        hc::hc_stream_mean(upo_t, normed_t, mixed_t, device.stream);
        hc::hc_gemm(inject_t, normed_t, inj_t, device.stream);
        hc::hc_inject_scale(inj_t, static_cast<float>(C), inj_t, device.stream);
        hc::hc_writeback(in_t, block_t, inj_t, out_t, device.stream);
        device.synchronize();

        std::vector<float> g_normed(HC * T), g_downo(L * T), g_upo(HC * T),
            g_mixed(H * T), g_inj(C * T), g_out(HC * T);
        auto d2h = [](std::vector<float>& dst, void* d, std::size_t n) {
            std::vector<std::uint16_t> tmp(n);
            HIP_CHECK(hipMemcpy(tmp.data(), d, n * 2, hipMemcpyDeviceToHost));
            dst.resize(n);
            for (std::size_t i = 0; i < n; ++i) {
                std::uint32_t bits = tmp[i] << 16;
                std::memcpy(&dst[i], &bits, 4);
            }
        };
        d2h(g_normed, d_normed, HC * T);
        d2h(g_downo, d_downo, L * T);
        d2h(g_upo, d_upo, HC * T);
        d2h(g_mixed, d_mixed, H * T);
        d2h(g_inj, d_inj, C * T);
        d2h(g_out, d_out, HC * T);

        // ---- FP64 oracle with BF16 intermediate rounding ----
        auto IN  = [&](int t, int i) { return bf16_round(h_in_f[i + t * HC]); };
        auto NRM = [&](int i) { return bf16_round(h_norm_f[i]); };
        auto DWN = [&](int o, int i) { return bf16_round(h_down_f[o + i * L]); };
        auto UPW = [&](int r, int i) { return bf16_round(h_up_f[r + i * HC]); };
        auto INJ = [&](int s, int i) { return bf16_round(h_inject_f[s + i * C]); };
        auto BLK = [&](int t, int j) { return bf16_round(h_block_f[j + t * H]); };

        std::vector<double> normed(HC * T);
        for (int t = 0; t < T; ++t)
            for (int g = 0; g < C; ++g) {
                double ss = 0.0;
                for (int j = 0; j < H; ++j) { double v = IN(t, g * H + j); ss += v * v; }
                const double scale = 1.0 / std::sqrt(ss / H + eps);
                for (int j = 0; j < H; ++j)
                    normed[(g * H + j) + t * HC] = bf16_round(IN(t, g * H + j) * scale * (1.0 + NRM(g * H + j)));
            }
        std::vector<double> downo(L * T);
        for (int t = 0; t < T; ++t)
            for (int o = 0; o < L; ++o) {
                double acc = 0.0;
                for (int i = 0; i < HC; ++i) acc += DWN(o, i) * normed[i + t * HC];
                double x = bf16_round(acc) / C;
                downo[o + t * L] = bf16_round(x * sig(x));
            }
        std::vector<double> upo(HC * T);
        for (int t = 0; t < T; ++t)
            for (int r = 0; r < HC; ++r) {
                double acc = 0.0;
                for (int i = 0; i < L; ++i) acc += UPW(r, i) * downo[i + t * L];
                upo[r + t * HC] = sig(bf16_round(acc));
            }
        std::vector<double> want_mixed(H * T);
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < H; ++j) {
                double acc = 0.0;
                for (int s = 0; s < C; ++s) acc += upo[(s * H + j) + t * HC] * normed[(s * H + j) + t * HC];
                want_mixed[j + t * H] = acc / C;
            }
        std::vector<double> want_inj(C * T);
        for (int t = 0; t < T; ++t)
            for (int s = 0; s < C; ++s) {
                double acc = 0.0;
                for (int i = 0; i < HC; ++i) acc += INJ(s, i) * normed[i + t * HC];
                want_inj[s + t * C] = 2.0 * sig(acc / C);
            }
        std::vector<double> want_out(HC * T);
        for (int t = 0; t < T; ++t)
            for (int s = 0; s < C; ++s)
                for (int j = 0; j < H; ++j)
                    want_out[(s * H + j) + t * HC] = IN(t, s * H + j) + BLK(t, j) * want_inj[s + t * C];

        check_close("normed", g_normed, normed);
        check_close("downo", g_downo, downo);
        check_close("upo", g_upo, upo);
        check_close("mixed", g_mixed, want_mixed);
        check_close("injection", g_inj, want_inj);
        check_close("writeback", g_out, want_out);

        for (void* p : {d_in, d_norm, d_down, d_up, d_inject, d_block, d_normed, d_downo,
                        d_upo, d_mixed, d_inj, d_out}) {
            HIP_CHECK(hipFree(p));
        }
        std::cout << "qwen4 hyper-connection 4-stream mix + write-back: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "qwen4 hyper-connection: FAIL: " << error.what() << "\n";
        return 1;
    }
}
