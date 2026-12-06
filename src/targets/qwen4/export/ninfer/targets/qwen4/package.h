#pragma once

// Qwen4-35B-A3B R9700 target package (C2a scaffold). A new target beside
// qwen3_8_27b / DiT / encoder / VAE. This chunk lands the config, the
// hyper-connection leaves, the registry entry and a stub load; the real
// artifact-driven load (fp8lut4 experts, QSA, GDN 32v, MoE, PLE, MTP, vision)
// is C4. The stub binds the hyper-connection (per-layer attn/mlp GatedResidual)
// and the top-level mixer with dummy device weights.
#include "ninfer/types.h"
#include "runtime/contract/types.h"
#include "core/tensor.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <memory>
#include <string_view>

namespace ninfer {

struct DeviceContext;

namespace artifact {
class Binder;
class MaterializedArtifact;
struct ArtifactIdentity;
struct MaterializationPlan;
} // namespace artifact

namespace targets::qwen4 {

struct Package;

namespace detail {

struct Qwen4StubWeights;  // defined in impl/package.cpp

enum class WeightsProfile : std::uint8_t {
    // C2a stub profile. C4 replaces this with the real fp8lut4-experts profile.
    R9700Stub,
};

class LoadPlan {
public:
    LoadPlan(LoadPlan&&) noexcept;
    LoadPlan& operator=(LoadPlan&&) noexcept;
    ~LoadPlan();
    LoadPlan(const LoadPlan&)            = delete;
    LoadPlan& operator=(const LoadPlan&) = delete;

    [[nodiscard]] const artifact::MaterializationPlan& materialization() const;

private:
    class Impl;
    explicit LoadPlan(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
    friend struct qwen4::Package;
};

class LoadedModel {
public:
    ~LoadedModel();
    [[nodiscard]] const detail::Qwen4StubWeights& weights() const;
    LoadedModel(const LoadedModel&)            = delete;
    LoadedModel& operator=(const LoadedModel&) = delete;
    LoadedModel(LoadedModel&&)                 = delete;
    LoadedModel& operator=(LoadedModel&&)      = delete;

private:
    class Impl;
    explicit LoadedModel(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
    friend struct qwen4::Package;
};

} // namespace detail

struct Package {
    static constexpr std::string_view model_id   = "qwen4-35b-a3b";
    static constexpr std::string_view target_key = "qwen4_35b_a3b_r9700";

    using WeightsProfile = detail::WeightsProfile;
    using LoadPlan       = detail::LoadPlan;
    using LoadedModel    = detail::LoadedModel;

    [[nodiscard]] static ModelSamplingDefaults sampling_defaults(std::string_view model);
    [[nodiscard]] static WeightsProfile resolve_weights(const artifact::ArtifactIdentity& identity);
    [[nodiscard]] static LoadPlan plan_load(artifact::Binder& binder, const EngineOptions& options,
                                            WeightsProfile weights_profile);
    [[nodiscard]] static std::unique_ptr<LoadedModel>
    construct_loaded_model(LoadPlan&& plan, artifact::MaterializedArtifact&& materialized);
};

} // namespace targets::qwen4
} // namespace ninfer
