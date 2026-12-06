#include "ninfer/targets/qwen4/package.h"

#include "config.h"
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

} // namespace

struct Qwen4StubWeights {
    std::vector<HcGatedResidualStub> attn; // [kLayers]
    std::vector<HcGatedResidualStub> mlp;  // [kLayers]
    HcGatedResidualStub mixer;             // use_combine = false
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
    return std::unique_ptr<detail::LoadedModel>(new detail::LoadedModel(std::move(impl)));
}

} // namespace ninfer::targets::qwen4
