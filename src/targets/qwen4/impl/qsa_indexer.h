#pragma once

// Qwen4 QSA (sparse full-attention) token indexer + indexer key-cache sizing.
//
// On each of the 10 full-attention layers Qwen4 does not read the whole KV cache. A lightweight
// per-token index QK projection feeds this selector, which scores mean-pooled key blocks and keeps
// the highest-scoring ones, yielding <= indexer_budget key tokens per query for the sparse read.
// This mirrors transformers' Qwen4ExpTextQSAIndexer on the contiguous causal path (prefill/decode);
// general 4-D mask visibility and mRoPE axis handling for multimodal positions are layered later
// (C3/C5). The persistent KV pool keeps its three planes (FP8-K / INT4-V / FP16 V-scale); the raw
// index keys live in a separate side buffer sized by qsa_indexer_cache_bytes().

#include "core/tensor.h"

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::targets::qwen4::detail {

// Byte size of the indexer key side buffer: one BF16 [index_head_dim] raw key per token, per QSA
// layer (indexer_kv_heads == 1). This is reported beside, and does not perturb, the KV pool.
[[nodiscard]] std::size_t qsa_indexer_cache_bytes(std::int64_t context_tokens, int qsa_layers,
                                                  int index_head_dim) noexcept;

// QSA token selection for one full-attention layer on the contiguous causal path.
//
//   q:        BF16 [index_head_dim, index_n_heads, Tq]  already q_layernorm'd and RoPE'd
//   keys:     BF16 [index_head_dim, Tkv]                raw indexer keys (side-buffer cache)
//   k_norm:   BF16 [index_head_dim]                     k_layernorm unit-offset gain (uses 1 + w)
//   qpos:     I32  [Tq]                                 absolute position p of each query; key t
//                                                        has position t (t in [0, Tkv))
//   selected: I32  [max_selected, Tq]                   output token ids, ascending, -1 padded
//
// For each query with position p: pool every complete block of `compress_ratio` keys (fp32 mean,
// BF16 rounded), apply k_layernorm (1 + k_norm), RoPE the first `rotary_dim` dims at the block's
// group-start position (1-D, theta), then score s_b = sum_h relu(q_h . k_b) / sqrt(index_head_dim).
// Keep the `block_topk` highest-scoring blocks (ties resolve to the lower block index), expand them
// to their token ids in ascending order, and append the tail tokens of the final partial block.
// max_selected = block_topk * compress_ratio + (compress_ratio - 1). The Op validates its scalars
// against the tensors and holds no persistent state.
void qsa_indexer_select(const Tensor& q, const Tensor& keys, const Tensor& k_norm,
                        const Tensor& qpos, float eps, float theta, int rotary_dim,
                        int compress_ratio, int block_topk, Tensor& selected, hipStream_t stream);

} // namespace ninfer::targets::qwen4::detail
