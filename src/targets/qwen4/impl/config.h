#pragma once

// Qwen4-35B-A3B R9700 target compile-time geometry. This is a new target beside
// qwen3_8_27b; it must not alter the 27B dims in qwen3_8_27b/impl/config.h.
//
// Confirmed shapes (C1): hidden 2048, 40 layers, 10 QSA / 30 GDN (full-attention
// every 4th layer), MoE 256 experts top-8 (expert inter 512 + shared expert inter
// 512), 4 hyper-connection streams (hc_count 4, hc_lowrank 256), vision merger out
// 2048. The 27B hybrid cadence (kHybridAttentionInterval = 4) is reused.

#include <ninfer/targets/qwen3/hybrid_topology.h>

#include <cstdint>

namespace ninfer::targets::qwen4::detail {

struct TextConfig {
    static constexpr int hidden       = 2048;
    static constexpr int layers       = 40;

    // Output head rows are padded; the tokenizer-addressable domain is smaller.
    static constexpr int output_rows  = 248320;
    static constexpr int token_domain = 248044;

    // Gated-DeltaNet (GDN) geometry: 16 key heads x 128, 32 value heads x 128 (2 V per K).
    static constexpr int gdn_conv_kernel      = 4;
    static constexpr int gdn_conv_state_width = gdn_conv_kernel - 1;
    static constexpr int gdn_key_heads        = 16;
    static constexpr int gdn_key_head_dim     = 128;
    static constexpr int gdn_value_heads      = 32;
    static constexpr int gdn_value_head_dim   = 128;

    // QSA (sparse) full-attention geometry: 16 query heads / 2 KV heads, head dim 256.
    static constexpr int query_heads = 16;
    static constexpr int kv_heads    = 2;
    static constexpr int head_dim    = 256;
    static constexpr int rotary_dim  = 64;

    static constexpr int key_dim   = gdn_key_heads * gdn_key_head_dim;
    static constexpr int value_dim = gdn_value_heads * gdn_value_head_dim;

    // MoE: 256 routed experts, top-8, expert intermediate 512; one shared expert inter 512.
    static constexpr int moe_experts              = 256;
    static constexpr int moe_top_k                = 8;
    static constexpr int moe_intermediate         = 512;
    static constexpr int shared_expert_intermediate = 512;

    static constexpr int full_attention_interval = qwen3::kHybridAttentionInterval;
    static constexpr float rms_epsilon           = 1.0e-6F;
    static constexpr float rope_theta            = 1.0e7F;

    [[nodiscard]] static constexpr bool is_full_attention(int layer) {
        return qwen3::is_full_attention_layer(layer);
    }
    [[nodiscard]] static constexpr int full_attention_layers() {
        return qwen3::full_attention_layers(layers);
    }
    [[nodiscard]] static constexpr int gdn_layers() { return qwen3::gdn_layers(layers); }
};

static_assert(TextConfig::full_attention_layers() == 10);
static_assert(TextConfig::gdn_layers() == 30);

// Hyper-connection (GatedResidual) geometry: 4 streams of `hidden`, low-rank 256 mix.
struct HyperConnectionConfig {
    static constexpr int count    = 4;
    static constexpr int lowrank  = 256;
    static constexpr int hidden   = TextConfig::hidden;
    static constexpr int hc_hidden = count * hidden; // 8192
};

struct VisionConfig {
    // Qwen4 reuses the shared BF16 vision backbone; only the merger output width is
    // per-target (2048, not the 27B 5120).
    static constexpr int output_hidden = TextConfig::hidden;
};

} // namespace ninfer::targets::qwen4::detail
