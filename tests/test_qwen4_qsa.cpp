// Qwen4 QSA unit (C2b):
//   1. Additive Text 16/2 RoPE leaf: qk_norm_rope (Text1D + TextMRoPE) and the plain rope() pair,
//      checked against an independent FP64 oracle; the 27B 24/4 shape still dispatches and matches.
//   2. QSA token indexer: mean-pool / k-norm / RoPE / relu-score top-k block selection vs oracle.
#include "ninfer/ops/rope.h"

#include "targets/qwen4/impl/config.h"
#include "targets/qwen4/impl/qsa_indexer.h"

#include "core/device.h"
#include "core/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qi = ninfer::targets::qwen4::detail;
using ninfer::DType;
using ninfer::Tensor;

namespace {

float prng(std::uint64_t seed) {
    std::uint64_t z = (seed += 0x9E3779B97F4A7C15ULL);
    z               = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z               = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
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

void* alloc(std::size_t bytes) {
    void* p = nullptr;
    HIP_CHECK(hipMalloc(&p, bytes));
    return p;
}
void h2d_bf(void* d, const std::vector<std::uint16_t>& h) {
    HIP_CHECK(hipMemcpy(d, h.data(), h.size() * 2, hipMemcpyHostToDevice));
}
std::vector<std::uint16_t> to_bf(const std::vector<float>& f) {
    std::vector<std::uint16_t> o(f.size());
    for (std::size_t i = 0; i < f.size(); ++i) { o[i] = f2bf16(f[i]); }
    return o;
}
std::vector<float> from_bf(void* d, std::size_t n) {
    std::vector<std::uint16_t> t(n);
    HIP_CHECK(hipMemcpy(t.data(), d, n * 2, hipMemcpyDeviceToHost));
    std::vector<float> o(n);
    for (std::size_t i = 0; i < n; ++i) {
        std::uint32_t b = static_cast<std::uint32_t>(t[i]) << 16;
        std::memcpy(&o[i], &b, 4);
    }
    return o;
}

void check_close(const char* what, const std::vector<float>& got, const std::vector<double>& want) {
    double max_rel = 0.0;
    for (std::size_t i = 0; i < want.size(); ++i) {
        const double rel = std::abs(got[i] - want[i]) / std::max(1.0, std::abs(want[i]));
        max_rel          = std::max(max_rel, rel);
        if (rel > 2e-2) {
            throw std::runtime_error(std::string(what) + " mismatch at " + std::to_string(i) +
                                     ": got " + std::to_string(got[i]) + " want " +
                                     std::to_string(want[i]));
        }
    }
    std::cout << what << " max_rel=" << max_rel << "\n";
}

constexpr float kTheta = 1.0e7f;
double freq(int i, int rotary) { return std::pow(static_cast<double>(kTheta), -2.0 * i / rotary); }

// ---- qk_norm_rope oracle for one head geometry ----
// q/k are BF16 source floats in [head_dim, heads, T] layout. mrope=false -> Text1D positions [T];
// mrope=true -> positions [3,T] (axis-major). Returns the oracle output in the same layout.
std::vector<double> qk_norm_rope_oracle(const std::vector<float>& x, const std::vector<float>& gain,
                                        const std::vector<std::int32_t>& pos, int heads, int T,
                                        bool mrope) {
    constexpr int D = 256, R = 64, H = R / 2; // rotate dims [0,64), pairs i,i+32
    const float eps = 1e-6f;
    std::vector<double> out(static_cast<std::size_t>(D) * heads * T);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < heads; ++h) {
            const std::size_t base = (static_cast<std::size_t>(t) * heads + h) * D;
            double ss              = 0.0;
            for (int j = 0; j < D; ++j) {
                const double v = bf16_round(x[base + j]);
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / D + eps);
            double n[D];
            for (int j = 0; j < D; ++j) {
                n[j] = bf16_round(static_cast<float>(bf16_round(x[base + j]) * inv *
                                                     (1.0 + bf16_round(gain[j]))));
            }
            for (int j = 0; j < D; ++j) { out[base + j] = n[j]; }
            for (int i = 0; i < H; ++i) {
                const int axis    = mrope ? (i % 3) : 0;
                const double p    = mrope ? pos[axis * T + t] : pos[t];
                const double ang  = p * freq(i, R);
                const double c    = std::cos(ang);
                const double s    = std::sin(ang);
                out[base + i]     = bf16_round(static_cast<float>(n[i] * c - n[i + H] * s));
                out[base + i + H] = bf16_round(static_cast<float>(n[i + H] * c + n[i] * s));
            }
        }
    }
    return out;
}

// Run qk_norm_rope on device for a given head geometry + profile, compare to the oracle.
void run_qk_norm_rope(ninfer::DeviceContext& dev, int QHeads, int KHeads, bool mrope,
                      const char* label) {
    constexpr int D = 256;
    const int T     = 5;
    const float eps = 1e-6f;
    std::vector<float> qf(static_cast<std::size_t>(D) * QHeads * T),
        kf(static_cast<std::size_t>(D) * KHeads * T), qn(D), kn(D);
    for (std::size_t i = 0; i < qf.size(); ++i) { qf[i] = prng(11 + i); }
    for (std::size_t i = 0; i < kf.size(); ++i) { kf[i] = prng(5003 + i); }
    for (int i = 0; i < D; ++i) {
        qn[i] = prng(7001 + i) * 0.5f;
        kn[i] = prng(9001 + i) * 0.5f;
    }
    std::vector<std::int32_t> pos;
    if (mrope) {
        pos.resize(static_cast<std::size_t>(3) * T);
        for (int a = 0; a < 3; ++a) {
            for (int t = 0; t < T; ++t) { pos[a * T + t] = t + a; }
        }
    } else {
        pos.resize(T);
        for (int t = 0; t < T; ++t) { pos[t] = t; }
    }

    void* dq = alloc(qf.size() * 2);
    void* dk = alloc(kf.size() * 2);
    void* dqn = alloc(D * 2);
    void* dkn = alloc(D * 2);
    void* dqo = alloc(qf.size() * 2);
    void* dko = alloc(kf.size() * 2);
    void* dpos = alloc(pos.size() * 4);
    h2d_bf(dq, to_bf(qf));
    h2d_bf(dk, to_bf(kf));
    h2d_bf(dqn, to_bf(qn));
    h2d_bf(dkn, to_bf(kn));
    HIP_CHECK(hipMemcpy(dpos, pos.data(), pos.size() * 4, hipMemcpyHostToDevice));

    Tensor q_t(dq, DType::BF16, {D, QHeads, T});
    Tensor k_t(dk, DType::BF16, {D, KHeads, T});
    Tensor qn_t(dqn, DType::BF16, {D, 1});
    Tensor kn_t(dkn, DType::BF16, {D, 1});
    Tensor qo_t(dqo, DType::BF16, {D, QHeads, T});
    Tensor ko_t(dko, DType::BF16, {D, KHeads, T});
    Tensor pos_t(dpos, DType::I32, mrope ? std::initializer_list<std::int32_t>{T, 3}
                                         : std::initializer_list<std::int32_t>{T});

    ninfer::ops::qk_norm_rope(pos_t, 64, kTheta, q_t, k_t, qn_t, kn_t, eps, qo_t, ko_t, dev.stream);
    dev.synchronize();

    auto gq = from_bf(dqo, qf.size());
    auto gk = from_bf(dko, kf.size());
    auto wq = qk_norm_rope_oracle(qf, qn, pos, QHeads, T, mrope);
    auto wk = qk_norm_rope_oracle(kf, kn, pos, KHeads, T, mrope);
    check_close((std::string(label) + " q").c_str(), gq, wq);
    check_close((std::string(label) + " k").c_str(), gk, wk);
    for (void* p : {dq, dk, dqn, dkn, dqo, dko, dpos}) { HIP_CHECK(hipFree(p)); }
}

// Plain rope() pair, 16/2, in place; oracle rotates first 64 dims only (no norm).
void run_plain_rope_16_2(ninfer::DeviceContext& dev) {
    constexpr int D = 256, R = 64, H = R / 2;
    const int T = 4, QHeads = 16, KHeads = 2;
    std::vector<float> qf(static_cast<std::size_t>(D) * QHeads * T),
        kf(static_cast<std::size_t>(D) * KHeads * T);
    for (std::size_t i = 0; i < qf.size(); ++i) { qf[i] = prng(21 + i); }
    for (std::size_t i = 0; i < kf.size(); ++i) { kf[i] = prng(8009 + i); }
    std::vector<std::int32_t> pos(T);
    for (int t = 0; t < T; ++t) { pos[t] = t + 1; }

    void* dq = alloc(qf.size() * 2);
    void* dk = alloc(kf.size() * 2);
    void* dpos = alloc(T * 4);
    h2d_bf(dq, to_bf(qf));
    h2d_bf(dk, to_bf(kf));
    HIP_CHECK(hipMemcpy(dpos, pos.data(), T * 4, hipMemcpyHostToDevice));
    Tensor q_t(dq, DType::BF16, {D, QHeads, T});
    Tensor k_t(dk, DType::BF16, {D, KHeads, T});
    Tensor pos_t(dpos, DType::I32, {T});
    ninfer::ops::rope(pos_t, 64, kTheta, q_t, k_t, dev.stream);
    dev.synchronize();

    auto oracle = [&](const std::vector<float>& src, int heads) {
        std::vector<double> out(src.size());
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < heads; ++h) {
                const std::size_t base = (static_cast<std::size_t>(t) * heads + h) * D;
                for (int j = 0; j < D; ++j) { out[base + j] = bf16_round(src[base + j]); }
                for (int i = 0; i < H; ++i) {
                    const double c = std::cos(pos[t] * freq(i, R));
                    const double s = std::sin(pos[t] * freq(i, R));
                    const double a = bf16_round(src[base + i]);
                    const double b = bf16_round(src[base + i + H]);
                    out[base + i]     = bf16_round(static_cast<float>(a * c - b * s));
                    out[base + i + H] = bf16_round(static_cast<float>(b * c + a * s));
                }
            }
        }
        return out;
    };
    check_close("plain rope 16/2 q", from_bf(dq, qf.size()), oracle(qf, QHeads));
    check_close("plain rope 16/2 k", from_bf(dk, kf.size()), oracle(kf, KHeads));
    for (void* p : {dq, dk, dpos}) { HIP_CHECK(hipFree(p)); }
}

// ---- indexer ----
void run_indexer(ninfer::DeviceContext& dev) {
    const int d = 128, n_heads = 4, ratio = 4, block_topk = 3, T = 20, rotary = 64;
    const float eps = 1e-6f;
    const int max_sel = block_topk * ratio + (ratio - 1); // 15

    std::vector<float> qf(static_cast<std::size_t>(d) * n_heads * T), kf(static_cast<std::size_t>(d) * T),
        knf(d);
    for (std::size_t i = 0; i < qf.size(); ++i) { qf[i] = prng(31 + i); }
    for (std::size_t i = 0; i < kf.size(); ++i) { kf[i] = prng(60013 + i); }
    for (int i = 0; i < d; ++i) { knf[i] = prng(90017 + i) * 0.5f; }
    std::vector<std::int32_t> qpos(T);
    for (int t = 0; t < T; ++t) { qpos[t] = t; }

    void* dq = alloc(qf.size() * 2);
    void* dk = alloc(kf.size() * 2);
    void* dkn = alloc(d * 2);
    void* dpos = alloc(T * 4);
    void* dsel = alloc(static_cast<std::size_t>(max_sel) * T * 4);
    h2d_bf(dq, to_bf(qf));
    h2d_bf(dk, to_bf(kf));
    h2d_bf(dkn, to_bf(knf));
    HIP_CHECK(hipMemcpy(dpos, qpos.data(), T * 4, hipMemcpyHostToDevice));

    Tensor q_t(dq, DType::BF16, {d, n_heads, T});
    Tensor k_t(dk, DType::BF16, {d, T});
    Tensor kn_t(dkn, DType::BF16, {d, 1});
    Tensor pos_t(dpos, DType::I32, {T});
    Tensor sel_t(dsel, DType::I32, {max_sel, T});
    qi::qsa_indexer_select(q_t, k_t, kn_t, pos_t, eps, kTheta, rotary, ratio, block_topk, sel_t,
                           dev.stream);
    dev.synchronize();

    std::vector<std::int32_t> got(static_cast<std::size_t>(max_sel) * T);
    HIP_CHECK(hipMemcpy(got.data(), dsel, got.size() * 4, hipMemcpyDeviceToHost));

    // FP64 oracle, replicating pool -> k-norm -> rope -> relu-score -> top-k -> expand+tail.
    std::vector<std::int32_t> want(static_cast<std::size_t>(max_sel) * T, -1);
    for (int q = 0; q < T; ++q) {
        const int p = qpos[q];
        const int num_complete = (p + 1) / ratio;
        const int nsel = std::min(block_topk, num_complete);
        std::vector<std::pair<double, int>> scores;
        for (int b = 0; b < num_complete; ++b) {
            std::vector<double> pooled(d);
            for (int j = 0; j < d; ++j) {
                double acc = 0.0;
                for (int t = 0; t < ratio; ++t) { acc += bf16_round(kf[j + (b * ratio + t) * d]); }
                pooled[j] = bf16_round(static_cast<float>(acc / ratio));
            }
            double ss = 0.0;
            for (int j = 0; j < d; ++j) { ss += pooled[j] * pooled[j]; }
            const double inv = 1.0 / std::sqrt(ss / d + eps);
            for (int j = 0; j < d; ++j) {
                pooled[j] = bf16_round(static_cast<float>(pooled[j] * inv * (1.0 + bf16_round(knf[j]))));
            }
            for (int i = 0; i < rotary / 2; ++i) {
                const double c = std::cos((b * ratio) * freq(i, rotary));
                const double s = std::sin((b * ratio) * freq(i, rotary));
                const double x0 = pooled[i];
                const double x1 = pooled[i + rotary / 2];
                pooled[i]              = x0 * c - x1 * s;
                pooled[i + rotary / 2] = x1 * c + x0 * s;
            }
            double score = 0.0;
            for (int h = 0; h < n_heads; ++h) {
                double dot = 0.0;
                for (int j = 0; j < d; ++j) {
                    dot += bf16_round(qf[(static_cast<std::size_t>(q) * n_heads + h) * d + j]) * pooled[j];
                }
                score += dot > 0.0 ? dot : 0.0;
            }
            scores.emplace_back(score / std::sqrt(static_cast<double>(d)), b);
        }
        // top-k by score (ties: lower block), then ascending by block.
        std::vector<std::pair<double, int>> sorted = scores;
        std::sort(sorted.begin(), sorted.end(), [](auto& a, auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        if (nsel > 0 && static_cast<int>(sorted.size()) > nsel) {
            const double gap = sorted[nsel - 1].first - sorted[nsel].first;
            if (gap <= 1e-3) {
                throw std::runtime_error("indexer test data not well separated at query " +
                                         std::to_string(q));
            }
        }
        std::vector<int> picked;
        for (int i = 0; i < nsel; ++i) { picked.push_back(sorted[i].second); }
        std::sort(picked.begin(), picked.end());
        int w = 0;
        for (int b : picked) {
            for (int t = 0; t < ratio; ++t) { want[static_cast<std::size_t>(w++) + static_cast<std::size_t>(q) * max_sel] = b * ratio + t; }
        }
        for (int t = num_complete * ratio; t <= p && t < T; ++t) {
            want[static_cast<std::size_t>(w++) + static_cast<std::size_t>(q) * max_sel] = t;
        }
    }
    for (std::size_t i = 0; i < want.size(); ++i) {
        if (got[i] != want[i]) {
            throw std::runtime_error("indexer selection mismatch at " + std::to_string(i) +
                                     ": got " + std::to_string(got[i]) + " want " +
                                     std::to_string(want[i]));
        }
    }
    std::cout << "indexer selection: PASS (" << T << " queries, ratio " << ratio << ", topk "
              << block_topk << ")\n";

    // indexer_cache_bytes contract: ctx * layers * head_dim * 2.
    const std::size_t bytes = qi::qsa_indexer_cache_bytes(262144, 10, 128);
    if (bytes != static_cast<std::size_t>(262144) * 10 * 128 * 2) {
        throw std::runtime_error("indexer_cache_bytes wrong: " + std::to_string(bytes));
    }
    std::cout << "indexer_cache_bytes(262144,10,128)=" << bytes << " (reported)\n";

    for (void* p : {dq, dk, dkn, dpos, dsel}) { HIP_CHECK(hipFree(p)); }
}

} // namespace

int main() {
    try {
        ninfer::DeviceContext device;
        // 16/2 additive leaf.
        run_qk_norm_rope(device, qi::QsaConfig::query_heads, qi::QsaConfig::kv_heads, false,
                         "qk_norm_rope 16/2 Text1D");
        run_qk_norm_rope(device, qi::QsaConfig::query_heads, qi::QsaConfig::kv_heads, true,
                         "qk_norm_rope 16/2 MRoPE");
        run_plain_rope_16_2(device);
        // 27B 24/4 still dispatches and matches (heretic shape preserved).
        run_qk_norm_rope(device, 24, 4, false, "qk_norm_rope 24/4 Text1D");
        run_qk_norm_rope(device, 24, 4, true, "qk_norm_rope 24/4 MRoPE");
        run_indexer(device);
        std::cout << "qwen4 QSA (16/2 RoPE leaf + indexer): PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "qwen4 QSA: FAIL: " << e.what() << "\n";
        return 1;
    }
}
