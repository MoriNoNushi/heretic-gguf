# SPDX-License-Identifier: AGPL-3.0-or-later
# Per-architecture registry — the entire arch-specific surface of heretic-gguf
# in one place. Each supported GGUF architecture registers an
# ArchSpec with:
#
#   * the component -> GGUF tensor mapping (Heretic ablates output projections
#     only: attention out-proj and MLP down-proj);
#   * the residual capture node name (the cb() node whose "<name>-<layer>"
#     instances the heretic-eval harness captures; passed to the harness via
#     the HERETIC_CAPTURE_NODE env var, no rebuild needed per arch);
#   * per-arch defaults: CoT-skip response prefix and the residual capture
#     semantics (capture_point): whether the captured node is a layer OUTPUT
#     (Heretic's hidden_states[il+1]) or a block INPUT (Heretic's
#     residual_directions[il], embedding-equivalent at index 0) — this decides
#     the per-layer direction pairing shift.
#
# Adding a new arch should be ~20 lines: one ArchSpec + one register() call.

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

# Canonical component names (shared by all archs; same names as Heretic's
# ablatable components plus the shared-expert extension).
COMPONENT_ATTN_OUT = "attn.o_proj"
COMPONENT_MLP_DOWN = "mlp.down_proj"
COMPONENT_MLP_DOWN_SHARED = "mlp.down_proj.shared"

# A tensor mapping entry is either a template ("blk.{layer}.ffn_down.weight")
# or a callable(layer) -> template | None (None = component absent on this
# layer, e.g. hybrid stacks where only some layers have full attention).
TensorMapping = Mapping[str, "str | Callable[[int], str | None]"]


@dataclass(frozen=True)
class ArchSpec:
    arch: str                          # GGUF general.architecture string
    capture_node: str                  # cb() node name ("<capture_node>-<il>")
    tensors: TensorMapping = field(default_factory=dict)
    response_prefix: str = ""          # default CoT-skip prefix
    capture_point: str = "layer_output"  # "layer_output" | "block_input":
                                       # what the capture node holds per layer
    notes: str = ""

    def __post_init__(self) -> None:
        if self.capture_point not in ("layer_output", "block_input"):
            raise ValueError(
                f"capture_point must be 'layer_output' or 'block_input', "
                f"got {self.capture_point!r}")

    @property
    def per_layer_direction_shift(self) -> int:
        """Per-layer scope pairs layer L with directions[L + shift].

        Heretic pairs layer L with residual_directions[L+1] — the layer's
        OUTPUT direction (model.py:511). On "layer_output" archs (qwen35moe,
        l_out-<il>) directions[L] IS that output direction: shift 0, exact.
        On "block_input" archs (deepseek4, hc_attn_pre-<il>) directions[L] is
        the layer's INPUT ≡ Heretic's residual_directions[L], so pairing
        shifts to L+1 — and the last layer then has no direction (its output
        was never captured) and is skipped in per-layer scope."""
        return 1 if self.capture_point == "block_input" else 0

    @property
    def all_components(self) -> tuple[str, ...]:
        return tuple(self.tensors)

    def tensor_name(self, component: str, layer: int) -> str | None:
        """GGUF tensor name for (component, layer), or None when the layer
        does not have that component (callers skip such layers)."""
        try:
            entry = self.tensors[component]
        except KeyError:
            raise ValueError(
                f"unknown component {component!r} for arch {self.arch!r} "
                f"(known: {sorted(self.tensors)})") from None
        if callable(entry):
            entry = entry(layer)
        return None if entry is None else entry.format(layer=layer)


# model is duck-typed here (anything with a .metadata dict) to avoid a
# circular import with gguf_io.
_ArchFactory = Callable[[object | None], ArchSpec]
_REGISTRY: dict[str, _ArchFactory] = {}


def register(arch: str, factory: _ArchFactory) -> None:
    _REGISTRY[arch] = factory


def supported_archs() -> list[str]:
    return sorted(_REGISTRY)


def get_arch_spec(arch: str, model: object | None = None) -> ArchSpec:
    try:
        factory = _REGISTRY[arch]
    except KeyError:
        raise ValueError(
            f"unsupported architecture {arch!r} "
            f"(registered: {supported_archs()}) — add an ArchSpec to "
            f"heretic_gguf/archs.py") from None
    return factory(model)


# ---------------------------------------------------------------------------
# deepseek4 (DeepSeek-V4-Flash-0731) — verified against
# src/models/deepseek4.cpp and the UD-Q4_K_XL GGUF tensor list.

_DEEPSEEK4 = ArchSpec(
    arch="deepseek4",
    # Hyper-connections x4: the residual is 4 parallel streams; we capture the
    # collapsed block INPUT "hc_attn_pre-<il>" (single n_embd vector, pre-norm,
    # deepseek4.cpp:1113-1118). That equals Heretic's residual_directions[il]
    # — index 0 IS the embedding-equivalent row (NOT dropped); what is missing
    # is the LAST layer's output direction. Per-layer scope therefore pairs
    # layer L with directions[L+1] (per_layer_direction_shift = 1) and skips
    # the last layer.
    capture_node="hc_attn_pre",
    capture_point="block_input",
    response_prefix="<think></think>",  # reasoning model: skip the CoT block
    tensors={
        # attn_output_a is grouped-low-rank and NOT LoRA-targetable in
        # llama.cpp (raw ggml_mul_mat); attn_output_b is the tensor whose
        # output lives in residual space.
        COMPONENT_ATTN_OUT: "blk.{layer}.attn_output_b.weight",
        COMPONENT_MLP_DOWN: "blk.{layer}.ffn_down_exps.weight",
        COMPONENT_MLP_DOWN_SHARED: "blk.{layer}.ffn_down_shexp.weight",
    },
)
register("deepseek4", lambda model: _DEEPSEEK4)


# ---------------------------------------------------------------------------
# qwen35moe (Qwen3.5/3.6 MoE, e.g. Qwen3.6-35B-A3B) — hybrid gated-delta-net /
# full-attention stack with fused experts. Verified against
# src/models/qwen35moe.cpp @ c5a4a0bb:
#   * end-of-layer residual is cb(cur, "l_out", il) — a plain residual stream
#     (no hyper-connections), so capture is Heretic-exact modulo the dropped
#     embedding row;
#   * res->t_layer_inp[il] is wired (llama_get_embeddings_layer_inp fallback);
#   * build_moe_ffn names top-k ids "ffn_moe_topk-<il>" (routing stats work);
#   * attn_output (full-attn layers), ssm_out (delta-net layers), ffn_down_exps
#     and ffn_down_shexp all go through build_lora_mm/build_moe_ffn -> all
#     LoRA-targetable.

def _qwen35moe(model: object | None) -> ArchSpec:
    interval = 4  # llama.cpp default when no attention.recurrent_layers KV
    if model is not None:
        v = getattr(model, "metadata", {}).get("qwen35moe.full_attention_interval")
        if v is not None:
            try:
                interval = int(v)
            except (TypeError, ValueError):
                pass

    def attn_out(layer: int) -> str:
        # Hybrid stack: full attention every `interval`-th layer
        # ((il+1) % interval == 0), gated delta net (linear attention)
        # elsewhere. ssm_out is the delta-net output projection into residual
        # space — the same ablation target as attn_output.
        if (layer + 1) % interval == 0:
            return "blk.{layer}.attn_output.weight"
        return "blk.{layer}.ssm_out.weight"

    return ArchSpec(
        arch="qwen35moe",
        capture_node="l_out",
        capture_point="layer_output",
        response_prefix="<think></think>",  # thinking model: skip the CoT block
        tensors={
            COMPONENT_ATTN_OUT: attn_out,
            COMPONENT_MLP_DOWN: "blk.{layer}.ffn_down_exps.weight",
            COMPONENT_MLP_DOWN_SHARED: "blk.{layer}.ffn_down_shexp.weight",
        },
        notes=("Plain residual stream (l_out-<il> == Heretic hidden_states[il+1]): "
               "directions[L] is layer L's output direction, so per-layer "
               "pairing is exact (shift 0); the embedding row is absent but "
               "unused by the optimizer ranges in practice. "
               "attn.o_proj covers attn_output on full-attention layers and "
               "ssm_out on gated-delta-net layers (both LoRA-able)."),
    )


register("qwen35moe", _qwen35moe)


# ---------------------------------------------------------------------------
# qwen4exp (Qwen3.8-Flash-Next) — hybrid gated-delta-net / QSA full-attention
# stack, 512 fused experts + gated shared expert, and hyper-connections x4
# (low-rank down/silu/up gate variant; the residual is 4 parallel streams).
# Verified against src/models/qwen4exp.cpp @ ef9fa1ba1 (PR ggml-org/llama.cpp
# #27742) and the UD-Q4_K_XL GGUF tensor list:
#   * build_hc_mix collapses the 4 streams to one n_embd vector per block
#     input; the attn/ffn/head mixes carry distinct cb() names
#     ("hc_attn_pre"/"hc_ffn_pre"/"hc_head_pre") via a local patch — stock
#     PR code names all three "hc_mixed", which fires twice per layer and
#     would silently capture the FFN-input mix;
#   * the collapsed attn mix is post-norm + post-gate (unlike deepseek4's
#     pre-norm hc_attn_pre) — a documented numeric deviation, same role:
#     directions[L] == Heretic's residual_directions[L] (block INPUT), so
#     per-layer scope pairs layer L with directions[L+1] and skips the last
#     layer, exactly like deepseek4;
#   * attn_output (QSA full-attn layers), ssm_out (delta-net layers),
#     ffn_down_exps and ffn_down_shexp all go through
#     build_lora_mm/build_moe_ffn -> all LoRA-targetable;
#   * build_moe_ffn names top-k ids "ffn_moe_topk-<il>" (routing stats work).

def _qwen4exp(model: object | None) -> ArchSpec:
    interval = 4  # llama.cpp default when no full_attention_interval KV
    if model is not None:
        v = getattr(model, "metadata", {}).get("qwen4exp.full_attention_interval")
        if v is not None:
            try:
                interval = int(v)
            except (TypeError, ValueError):
                pass

    def attn_out(layer: int) -> str:
        # Hybrid stack: QSA full attention every `interval`-th layer
        # ((il+1) % interval == 0), gated delta net (linear attention)
        # elsewhere. ssm_out is the delta-net output projection into residual
        # space — the same ablation target as attn_output.
        if (layer + 1) % interval == 0:
            return "blk.{layer}.attn_output.weight"
        return "blk.{layer}.ssm_out.weight"

    return ArchSpec(
        arch="qwen4exp",
        capture_node="hc_attn_pre",
        capture_point="block_input",
        response_prefix="<think></think>",  # thinking model: skip the CoT block
        tensors={
            COMPONENT_ATTN_OUT: attn_out,
            COMPONENT_MLP_DOWN: "blk.{layer}.ffn_down_exps.weight",
            COMPONENT_MLP_DOWN_SHARED: "blk.{layer}.ffn_down_shexp.weight",
        },
        notes=("Hyper-connections x4 (low-rank variant): we capture the "
               "collapsed block INPUT hc_attn_pre-<il> (post-norm/gate, "
               "unlike deepseek4's pre-norm node), so per-layer pairing "
               "shifts to directions[L+1] and the last layer is skipped "
               "(capture_point = 'block_input', same as deepseek4). "
               "attn.o_proj covers attn_output on QSA full-attention layers "
               "and ssm_out on gated-delta-net layers (both LoRA-able)."),
    )


register("qwen4exp", _qwen4exp)


# ---------------------------------------------------------------------------
# glm5-next (GLM-5.3-Flash) — hybrid KDA (kimi-delta-attention) / MLA+lightning-
# indexer stack, 288 fused experts + 1 shared, hyper-connections x4 (full-rank
# Sinkhorn mix like deepseek4, NOT qwen4exp's low-rank variant), and 3 leading
# dense layers. Verified against src/models/glm5-next.cpp @ 23b0202a1
# (mainline; support merged as PR ggml-org/llama.cpp #27773, arch name
# "glm5-next" — the unsloth PR #27754 conversion wrote "glm5next", fixed in
# the GGUFs by fix_glm5next_arch.py) and the UD-IQ4_XS GGUF tensor list:
#   * build_hc_pre collapses the 4 streams pre-norm and cb's it as
#     "hc_attn_pre-<il>" — same node name AND semantics as deepseek4
#     (block INPUT ≡ Heretic's residual_directions[il]): per-layer scope pairs
#     layer L with directions[L+1] and skips the last layer. No capture patch
#     needed (unlike qwen4exp).
#   * attn_output.weight is the out-projection on BOTH layer types (KDA
#     d_inner=8192 -> n_embd, MLA absorbed -> n_embd). Both paths use
#     build_lora_mm upstream at the current pin, so attn.o_proj covers all
#     45 layers without a local patch.
#   * FFN: layers < leading_dense_block_count (3) are dense
#     (ffn_down.weight, Q8_0); the rest are MoE (ffn_down_exps.weight,
#     IQ4_XS in the UD-IQ4_XS quant) + one shared expert (ffn_down_shexp).
#   * build_moe_ffn names top-k ids "ffn_moe_topk-<il>" (routing stats work).

def _glm5next(model: object | None) -> ArchSpec:
    n_dense = 3  # llama.cpp default when no leading_dense_block_count KV
    if model is not None:
        v = getattr(model, "metadata", {}).get("glm5-next.leading_dense_block_count")
        if v is not None:
            try:
                n_dense = int(v)
            except (TypeError, ValueError):
                pass

    def mlp_down(layer: int) -> str:
        # Leading dense layers have a plain FFN; MoE layers the fused experts.
        if layer < n_dense:
            return "blk.{layer}.ffn_down.weight"
        return "blk.{layer}.ffn_down_exps.weight"

    def mlp_down_shared(layer: int) -> str | None:
        # The shared expert exists on MoE layers only.
        if layer < n_dense:
            return None
        return "blk.{layer}.ffn_down_shexp.weight"

    return ArchSpec(
        arch="glm5-next",
        capture_node="hc_attn_pre",
        capture_point="block_input",
        # Thinking model: the GLM template's generation prompt already opens
        # "<|assistant|><think>", so the CoT-skip prefix just CLOSES it.
        response_prefix="</think>",
        tensors={
            # attn_output.weight is the residual-space out-proj on both KDA
            # and MLA layers (both use build_lora_mm upstream).
            COMPONENT_ATTN_OUT: "blk.{layer}.attn_output.weight",
            COMPONENT_MLP_DOWN: mlp_down,
            COMPONENT_MLP_DOWN_SHARED: mlp_down_shared,
        },
        notes=("Hyper-connections x4 (full-rank Sinkhorn mix, like deepseek4): "
               "we capture the collapsed pre-norm block INPUT hc_attn_pre-<il> "
               "(native cb name in the PR), so per-layer pairing shifts to "
               "directions[L+1] and the last layer is skipped "
               "(capture_point = 'block_input', same as deepseek4). "
               "attn.o_proj = attn_output.weight on all layers via upstream "
               "build_lora_mm; mlp.down_proj = ffn_down.weight on the 3 "
               "leading dense layers, ffn_down_exps.weight elsewhere."),
    )


register("glm5-next", _glm5next)


# ---------------------------------------------------------------------------
# mimo2 (MiMo-V2/V2.5/V2.6-Flash) — plain residual stream, hybrid sliding-
# window / full attention (is_swa pattern + attn sinks), sigmoid-gated MoE
# with 256 fused experts and exp_probs_b bias, and a single leading dense
# layer (layer 0; llama.cpp picks the dense branch when ffn_gate_inp is
# absent). Verified against src/models/mimo2.cpp @ f30bed887 (support merged
# upstream long before the glm5-next pin — PRs #18328/#22493/#26228/#26412)
# and the MiMo-V2.6-Flash-RL MXFP4 GGUF tensor list:
#   * end-of-layer residual is cb(cur, "l_out", il) — a plain residual stream
#     (no hyper-connections), so capture is Heretic-exact modulo the dropped
#     embedding row, same as qwen35moe;
#   * wo (attn_output.weight, fused-qkv attention incl. SWA layers) goes
#     through build_attn -> build_lora_mm, and ffn_down/ffn_down_exps through
#     build_ffn/build_moe_ffn -> all LoRA-targetable, no local patch needed;
#   * build_moe_ffn names top-k ids "ffn_moe_topk-<il>" (routing stats work);
#   * no shared expert (no ffn_down_shexp tensors) — the shared component is
#     simply not registered;
#   * the trunk-only GGUF (no nextn tensors, no nextn_predict_layers key)
#     needs no block_count adjustment.

def _mimo2(model: object | None) -> ArchSpec:
    n_dense = 1  # layer 0 is dense (no ffn_gate_inp tensor in the GGUF)

    def mlp_down(layer: int) -> str:
        # Layer 0 has a plain FFN; layers 1+ the fused experts.
        if layer < n_dense:
            return "blk.{layer}.ffn_down.weight"
        return "blk.{layer}.ffn_down_exps.weight"

    return ArchSpec(
        arch="mimo2",
        capture_node="l_out",
        capture_point="layer_output",
        # Thinking model: the template's generation prompt ends with
        # "<|im_start|>assistant\n" and the model opens <think> itself, so the
        # CoT-skip prefix supplies an empty closed think block.
        response_prefix="<think></think>",
        tensors={
            COMPONENT_ATTN_OUT: "blk.{layer}.attn_output.weight",
            COMPONENT_MLP_DOWN: mlp_down,
        },
        notes=("Plain residual stream (l_out-<il> == Heretic hidden_states[il+1]): "
               "directions[L] is layer L's output direction, so per-layer "
               "pairing is exact (shift 0); the embedding row is absent but "
               "unused by the optimizer ranges in practice. "
               "attn.o_proj = attn_output.weight on all layers (SWA and full "
               "attention alike); mlp.down_proj = ffn_down.weight on the "
               "dense layer 0, ffn_down_exps.weight on MoE layers 1+. No "
               "shared expert."),
    )


register("mimo2", _mimo2)


# ---------------------------------------------------------------------------
# minimax-m3 / minimaxm31_sakura (MiniMax-M3 and MiniMax-M3.1-Flash) — plain
# residual stream, MiniMax Sparse Attention, sigmoid-gated MoE with fused
# experts and a shared expert, and leading dense MLP layers. Originally
# verified against src/models/minimax-m3.cpp @ 970b51ce7; M3.1 and quant
# scales are native at the current pin, with llama_cpp_minimax_m31.patch
# retaining the Sakura alias and legacy all-layer-indexer detection:
#   * end-of-layer residual is cb(cur, "l_out", il), so per-layer direction
#     pairing is exact;
#   * attn_output.weight goes through build_attn/build_lora_mm on every layer,
#     and ffn_down/ffn_down_exps/ffn_down_shexp through
#     build_ffn/build_moe_ffn -> all are LoRA-targetable stock;
#   * build_moe_ffn names top-k ids "ffn_moe_topk-<il>" (routing stats work);
#   * the Sakura conversion uses architecture minimaxm31_sakura with
#     minimax-m3.* metadata keys; GGUFModel handles that metadata prefix alias.

def _minimax_m3(model: object | None, arch: str) -> ArchSpec:
    n_dense = 3
    if model is not None:
        metadata = getattr(model, "metadata", {})
        prefix = getattr(model, "metadata_prefix", arch)
        v = metadata.get(f"{prefix}.leading_dense_block_count")
        if v is not None:
            try:
                n_dense = int(v)
            except (TypeError, ValueError):
                pass

    def mlp_down(layer: int) -> str:
        if layer < n_dense:
            return "blk.{layer}.ffn_down.weight"
        return "blk.{layer}.ffn_down_exps.weight"

    def mlp_down_shared(layer: int) -> str | None:
        if layer < n_dense:
            return None
        return "blk.{layer}.ffn_down_shexp.weight"

    return ArchSpec(
        arch=arch,
        capture_node="l_out",
        capture_point="layer_output",
        # The M3/M3.1 template uses <mm:think>, and its adaptive generation
        # prompt does not open a think block. Supplying the closing tag makes
        # an empty reasoning block without enabling the template's forced
        # thinking mode.
        response_prefix="</mm:think>",
        tensors={
            COMPONENT_ATTN_OUT: "blk.{layer}.attn_output.weight",
            COMPONENT_MLP_DOWN: mlp_down,
            COMPONENT_MLP_DOWN_SHARED: mlp_down_shared,
        },
        notes=("Plain residual stream (l_out-<il> == Heretic hidden_states[il+1]): "
               "directions[L] is layer L's output direction, so per-layer "
               "pairing is exact (shift 0). attn.o_proj = attn_output.weight "
               "on all layers; mlp.down_proj = ffn_down.weight on the leading "
               "dense layers and ffn_down_exps.weight on MoE layers. The "
               "shared expert exists on MoE layers only."),
    )


register("minimax-m3", lambda model: _minimax_m3(model, "minimax-m3"))
register("minimaxm31_sakura", lambda model: _minimax_m3(model, "minimaxm31_sakura"))


# ---------------------------------------------------------------------------
# nemochonk (Mistral 5 Nano/Flash Preview) — wide residual stream x3, hybrid
# GDP / sparse-MQA attention, and latent routed experts plus a shared expert.
# Verified against src/models/nemochonk.cpp @ 80ca635e1 and the Flash IQ2_M
# GGUF tensor list:
#   * attn_norm-<il> is the normalized, collapsed block INPUT read from the
#     three residual streams (post-norm, like qwen4exp's capture deviation);
#   * attn_output.weight is LoRA-targetable on both attention variants;
#   * routed down-projections emit moe_latent_size values, not residual-space
#     values. mlp.down_proj therefore targets ffn_latent_up.weight, whose
#     output is in residual space. It is a shared 2-D tensor, so grouped and
#     routing expert strengths do not apply to this architecture;
#   * dense layers use ffn_down.weight and MoE layers have a residual-space
#     shared-expert ffn_down_shexp.weight.


def _nemochonk(model: object | None) -> ArchSpec:
    metadata = getattr(model, "metadata", {}) if model is not None else {}

    def layer_hparam(key: str, layer: int) -> int:
        def scalar(item: object) -> int:
            return int(item.flat[0]) if hasattr(item, "flat") else int(item)

        value = metadata.get(key)
        if value is None:
            return 0
        if isinstance(value, list):
            return scalar(value[0] if len(value) == 1 else value[layer])
        return scalar(value)

    def has_routed_moe(layer: int) -> bool:
        return layer_hparam("nemochonk.expert_feed_forward_length", layer) > 0

    def mlp_down(layer: int) -> str | None:
        if has_routed_moe(layer):
            return "blk.{layer}.ffn_latent_up.weight"
        if layer_hparam("nemochonk.feed_forward_length", layer) > 0:
            return "blk.{layer}.ffn_down.weight"
        return None

    def mlp_down_shared(layer: int) -> str | None:
        if not has_routed_moe(layer):
            return None
        return "blk.{layer}.ffn_down_shexp.weight"

    return ArchSpec(
        arch="nemochonk",
        capture_node="attn_norm",
        capture_point="block_input",
        # The generation prompt ends at [/INST] and the model opens [THINK]
        # itself, so supply an empty closed reasoning block.
        response_prefix="[THINK][/THINK]",
        tensors={
            COMPONENT_ATTN_OUT: "blk.{layer}.attn_output.weight",
            COMPONENT_MLP_DOWN: mlp_down,
            COMPONENT_MLP_DOWN_SHARED: mlp_down_shared,
        },
        notes=("Wide residual stream x3: attn_norm-<il> is the collapsed, "
               "normalized block input, so per-layer scope uses directions[L+1] "
               "and skips the last layer. Routed experts use a latent output "
               "space; mlp.down_proj targets their shared residual-space "
               "ffn_latent_up projection instead of per-expert down tensors. "
               "Dense layers use ffn_down.weight; shared experts are present "
               "on MoE layers only."),
    )


register("nemochonk", _nemochonk)
