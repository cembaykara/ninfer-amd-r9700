#include "ninfer/targets/qwen4/package.h"

#include "config.h"
#include "qsa_indexer.h"
#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "core/device.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ninfer::targets::qwen4 {
namespace detail {

namespace {

constexpr int kHidden  = HyperConnectionConfig::hidden;   // 2048
constexpr int kCount   = HyperConnectionConfig::count;    // 4
constexpr int kLowrank = HyperConnectionConfig::lowrank;  // 256
constexpr int kHc      = HyperConnectionConfig::hc_hidden; // 8192

// Serve context floor used to report the planned indexer side-buffer bytes (index plan: >= 250K,
// target 262144).
constexpr std::int64_t kServeContextFloor = 262144;

// One GatedResidual weight set (per decoder sub-block, or the top-level mixer).
struct HcGatedResidualStub {
    Tensor hc_norm;      // [8192] BF16
    Tensor mix_down;     // [256, 8192] BF16
    Tensor mix_up;       // [8192, 256] BF16
    Tensor block_inject; // [4, 8192] BF16 (unset for the mixer)
};

[[nodiscard]] Tensor make_bf16_tensor(std::vector<void*>& allocations, std::int32_t r,
                                      std::int32_t c) {
    void* p = nullptr;
    const std::size_t bytes = static_cast<std::size_t>(r) * c * 2U;
    HIP_CHECK(hipMalloc(&p, bytes));
    HIP_CHECK(hipMemset(p, 0, bytes));
    allocations.push_back(p);
    return Tensor(p, DType::BF16, {r, c});
}

[[nodiscard]] HcGatedResidualStub make_gated_residual(std::vector<void*>& allocations,
                                                      bool with_inject) {
    HcGatedResidualStub w;
    w.hc_norm      = make_bf16_tensor(allocations, kHc, 1);
    w.mix_down     = make_bf16_tensor(allocations, kLowrank, kHc);
    w.mix_up       = make_bf16_tensor(allocations, kHc, kLowrank);
    if (with_inject) { w.block_inject = make_bf16_tensor(allocations, kCount, kHc); }
    return w;
}

// One full-attention (QSA) layer: the 16Q/2KV gated attention projections plus the lightweight
// token indexer (index QK projection and its q/k layernorms). RoPE is the additive Text 16/2 leaf;
// the indexer feeds qsa_indexer_select.
struct QsaStub {
    Tensor index_qk_proj; // [2176, 2048]
    Tensor index_q_norm;  // [128]
    Tensor index_k_norm;  // [128]
    Tensor q_proj;        // [8192, 2048] (query | gate)
    Tensor k_proj;        // [512, 2048]
    Tensor v_proj;        // [512, 2048]
    Tensor o_proj;        // [2048, 4096]
    Tensor q_norm;        // [256]
    Tensor k_norm;        // [256]
};

[[nodiscard]] QsaStub make_qsa(std::vector<void*>& allocations) {
    using Q = QsaConfig;
    using I = IndexerConfig;
    QsaStub w;
    w.index_qk_proj = make_bf16_tensor(allocations, I::qk_proj_out, I::hidden);
    w.index_q_norm  = make_bf16_tensor(allocations, I::head_dim, 1);
    w.index_k_norm  = make_bf16_tensor(allocations, I::head_dim, 1);
    w.q_proj        = make_bf16_tensor(allocations, Q::q_proj_out, Q::hidden);
    w.k_proj        = make_bf16_tensor(allocations, Q::k_proj_out, Q::hidden);
    w.v_proj        = make_bf16_tensor(allocations, Q::v_proj_out, Q::hidden);
    w.o_proj        = make_bf16_tensor(allocations, Q::hidden, Q::o_proj_in);
    w.q_norm        = make_bf16_tensor(allocations, Q::head_dim, 1);
    w.k_norm        = make_bf16_tensor(allocations, Q::head_dim, 1);
    return w;
}

} // namespace

struct Qwen4StubWeights {
    std::vector<HcGatedResidualStub> attn; // [kLayers]
    std::vector<HcGatedResidualStub> mlp;  // [kLayers]
    std::vector<QsaStub> qsa;              // [full-attention layers] (10)
    HcGatedResidualStub mixer;             // use_combine = false
    // Planned indexer key side-buffer footprint at the serve context floor (reported beside the KV
    // pool; the runtime cache itself is allocated artifact-driven in C5).
    std::size_t indexer_cache_bytes = 0;
    std::vector<void*> allocations;

    ~Qwen4StubWeights() {
        for (void* p : allocations) {
            if (p != nullptr) { (void)hipFree(p); }
        }
    }
};

struct LoadPlan::Impl {
    artifact::MaterializationPlan plan;
};

struct LoadedModel::Impl {
    Qwen4StubWeights weights;
};

} // namespace detail

detail::LoadPlan::LoadPlan(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
detail::LoadPlan::LoadPlan(LoadPlan&&) noexcept = default;
detail::LoadPlan& detail::LoadPlan::operator=(LoadPlan&&) noexcept = default;
detail::LoadPlan::~LoadPlan() = default;
const artifact::MaterializationPlan& detail::LoadPlan::materialization() const {
    return impl_->plan;
}

detail::LoadedModel::LoadedModel(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
detail::LoadedModel::~LoadedModel() = default;
const detail::Qwen4StubWeights& detail::LoadedModel::weights() const { return impl_->weights; }

ModelSamplingDefaults Package::sampling_defaults(std::string_view model) {
    (void)model;
    return ModelSamplingDefaults{};
}

detail::WeightsProfile Package::resolve_weights(const artifact::ArtifactIdentity& identity) {
    (void)identity;
    return detail::WeightsProfile::R9700Stub;
}

detail::LoadPlan Package::plan_load(artifact::Binder& binder, const EngineOptions& options,
                                    detail::WeightsProfile weights_profile) {
    (void)binder;
    (void)options;
    (void)weights_profile;
    // C2a stub: no artifact tensors are read; C4 binds the real fp8lut4/QSA/GDN/MoE set.
    return detail::LoadPlan(std::make_unique<detail::LoadPlan::Impl>());
}

std::unique_ptr<detail::LoadedModel>
Package::construct_loaded_model(LoadPlan&& plan, artifact::MaterializedArtifact&& materialized) {
    (void)plan;
    (void)materialized;
    auto impl = std::make_unique<detail::LoadedModel::Impl>();
    auto& w   = impl->weights;
    w.attn.reserve(detail::TextConfig::layers);
    w.mlp.reserve(detail::TextConfig::layers);
    for (int layer = 0; layer < detail::TextConfig::layers; ++layer) {
        w.attn.push_back(detail::make_gated_residual(w.allocations, /*with_inject=*/true));
        w.mlp.push_back(detail::make_gated_residual(w.allocations, /*with_inject=*/true));
    }
    w.mixer = detail::make_gated_residual(w.allocations, /*with_inject=*/false);
    // QSA projections + indexer weights for the 10 full-attention layers.
    w.qsa.reserve(detail::QsaConfig::layers());
    for (int layer = 0; layer < detail::QsaConfig::layers(); ++layer) {
        w.qsa.push_back(detail::make_qsa(w.allocations));
    }
    w.indexer_cache_bytes = detail::qsa_indexer_cache_bytes(
        detail::kServeContextFloor, detail::QsaConfig::layers(), detail::IndexerConfig::head_dim);
    return std::unique_ptr<detail::LoadedModel>(new detail::LoadedModel(std::move(impl)));
}

} // namespace ninfer::targets::qwen4
