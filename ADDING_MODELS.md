# Adding a new model or architecture

Support is registered per **GGUF architecture**, not per individual checkpoint.
A new model size, fine-tune, or quantization that uses an already registered
`general.architecture` normally needs only a configuration file. Do not add a
new `ArchSpec` for those models.

A new architecture needs four pieces of information:

1. Which GGUF tensors receive the attention and MLP ablations.
2. Which llama.cpp graph node contains one residual vector per layer.
3. Whether that node is a layer output or a block input.
4. Which response prefix, if any, skips the model's reasoning block.

These are collected in `heretic_gguf/archs.py`. The optimizer, direction math,
adapter writer, merged exporter, multi-shard reader, and quantization fallback
are shared across architectures.

## 1. Check whether support already exists

Read `general.architecture` and compare it with `supported_archs()`:

```bash
python - <<'PY'
from heretic_gguf.archs import supported_archs
from heretic_gguf.gguf_io import GGUFModel

m = GGUFModel("/path/to/model-or-first-shard.gguf")
print("architecture:", m.arch)
print("registered:", supported_archs())
print("layers:", m.n_layers, "embedding:", m.n_embd, "experts:", m.n_experts)
PY
```

For a multi-shard GGUF, pass shard 1. This only indexes metadata and tensors;
it does not modify or dequantize the model.

If the architecture is registered, run the offline selftest and then the
runtime validation below. Investigate conversion differences only if those
checks fail. In particular, a conversion may use a familiar architecture name
while changing tensor names, metadata prefixes, tensor dimensions, or the chat
template.

## 2. Confirm llama.cpp supports the model

Use the commit in `LLAMA_CPP_PIN` and the release harness. Before testing
Heretic-specific code, confirm that llama.cpp can:

- load the GGUF without unexpected or missing tensors;
- render its chat template correctly;
- produce finite logits and coherent greedy generation.

If llama.cpp cannot do this, fix or update that support first. Adding an
`ArchSpec` cannot supply a missing model implementation.

## 3. Inspect the GGUF tensor layout

List the candidate output projections and their ggml shapes. ggml dimensions
are `[in, out]` for 2-D tensors and `[in, out, experts]` for fused experts.

```bash
python - <<'PY'
from heretic_gguf.gguf_io import GGUFModel

m = GGUFModel("/path/to/model-or-first-shard.gguf")
needles = ("attn_output", "ssm_out", "ffn_down", "ffn_latent_up")
for layer in range(m.n_layers):
    prefix = f"blk.{layer}."
    for name, ref in m.tensors.items():
        if name.startswith(prefix) and name.endswith(".weight") \
                and any(part in name for part in needles):
            print(layer, name, ref.ggml_shape, ref.qtype.name)
PY
```

The usual component mapping is:

- `attn.o_proj` -> `blk.{layer}.attn_output.weight`.
- A recurrent or linear-attention layer may use
  `blk.{layer}.ssm_out.weight` instead.
- A factorized attention output may need `attn_output_b.weight`, because the
  `_a` projection does not emit a residual-space vector.
- Dense `mlp.down_proj` -> `blk.{layer}.ffn_down.weight`.
- Fused-expert `mlp.down_proj` -> `blk.{layer}.ffn_down_exps.weight`.
- Optional shared expert -> `blk.{layer}.ffn_down_shexp.weight`.

Every target must output `n_embd` values per token. A routed down-projection
that emits a lower-dimensional latent vector is not a valid directional
ablation target. If the model later projects that latent output back to residual
space, the shared up-projection may be the correct 2-D target instead. This is
why NemoChonk maps `mlp.down_proj` to `ffn_latent_up.weight` and uses
`expert_mode = "shared"`.

Next, inspect `src/models/<arch>.cpp` in the pinned llama.cpp tree. Confirm that
each selected tensor is applied through `build_lora_mm`, `build_lora_mm_id`, or
the shared `build_ffn`/`build_moe_ffn` paths. A raw `ggml_mul_mat` bypasses the
LoRA overlay even when the GGUF tensor name looks standard. That requires a
runtime change or a different target, not just a Python mapping.

For hybrid stacks, use a callable mapping that returns the correct template for
each layer, or `None` when the component is absent. Read layer intervals and
leading-dense-layer counts from GGUF metadata when available. Checking actual
per-layer tensor presence is also a useful safeguard against conversion
metadata errors.

## 4. Choose and verify the residual capture node

The harness captures graph nodes named `<capture_node>-<layer>` through
llama.cpp's `cb_eval` callback. Find candidates with:

```bash
rg 'cb\(' src/models/<arch>.cpp
```

For an ordinary residual stream, `l_out` is commonly the end-of-layer output.
The node must be:

- exactly one `n_embd`-wide vector per token;
- unique at the intended point in each trunk layer;
- contiguous;
- F32, F16, or BF16;
- available for every layer expected by `GGUFModel.n_layers`.

A wide residual with several parallel streams is not suitable merely because
its node is named `l_out`. Capture the collapsed `n_embd` block input instead,
as the hyper-connection architectures do. Likewise, a node fired by attention
and FFN subblocks under the same name is ambiguous and needs distinct runtime
names.

Set `capture_point` according to the node's semantics:

- `layer_output`: `directions[L]` is the output of layer L. Per-layer ablation
  of layer L uses `directions[L]`, so the direction shift is 0. Heretic's
  embedding row is absent, which does not affect the optimizer's usual range.
- `block_input`: `directions[L]` is the input of layer L. Per-layer ablation of
  layer L uses `directions[L + 1]`; the last layer has no captured output
  direction and is skipped. Index 0 is the embedding-equivalent direction.

Pre-norm and post-norm captures are numerically different. Record which one is
used, but do not infer residual semantics from the node name alone.

`capture_node` in the configuration can override an existing spec for
experiments. A missing usable callback, a non-contiguous view, or a model that
only wires `res->t_layer_inp` requires harness work; the current harness's
callback capture cannot be made universal by changing a configuration string.

## 5. Determine the response prefix

Prefer the GGUF-embedded chat template. Inspect the rendered generation prompt
and the model's reasoning delimiters:

- Non-reasoning models normally use an empty prefix.
- If reasoning has not yet been opened, a pair such as `<think></think>` skips
  it.
- If the template already opened the reasoning block, supply only its closing
  tag, such as `</think>`.
- Models with custom delimiters need their own equivalent pair or closing tag.

The configuration value `response_prefix = "none"` is a sentinel that forces an
empty prefix and therefore evaluates with thinking enabled. Do not use that
sentinel as an `ArchSpec.response_prefix` default. When scoring final answers
with `keyword_strip_thinking = true`, note that the current scorer splits on
`</think>` specifically; other closing delimiters require a scorer extension.

## 6. Register the architecture

Add the spec to `heretic_gguf/archs.py`. A standard MoE with layer-output
capture can be as small as:

```python
_FOO = ArchSpec(
    arch="foo",  # exact GGUF general.architecture value
    capture_node="l_out",
    capture_point="layer_output",
    response_prefix="",
    tensors={
        COMPONENT_ATTN_OUT: "blk.{layer}.attn_output.weight",
        COMPONENT_MLP_DOWN: "blk.{layer}.ffn_down_exps.weight",
        COMPONENT_MLP_DOWN_SHARED: "blk.{layer}.ffn_down_shexp.weight",
    },
)
register("foo", lambda model: _FOO)
```

Omit `COMPONENT_MLP_DOWN_SHARED` when no shared expert exists. The shared
component is optional at runtime and is enabled explicitly with:

```toml
components = ["attn.o_proj", "mlp.down_proj", "mlp.down_proj.shared"]
```

Use a factory instead of a constant when metadata controls per-layer mappings.
Existing factories in `archs.py` show hybrid attention, leading dense layers,
metadata aliases, and latent-expert handling.

Additional code is needed only for a real mismatch:

- Add a metadata-prefix alias in `GGUFModel` if `general.architecture` and the
  architecture metadata keys deliberately differ.
- Add dequantization support only for an unsupported quantization type. The
  pip-gguf CPU fallback is automatic; merged export already preflights whether
  the selected types can be requantized.
- Change the harness only when capture or routing hooks are absent or invalid.
- Add a runtime workaround only after reproducing and diagnosing the specific
  runtime failure.

`nextn_predict_layers` subtraction and ordinary multi-shard handling are
already generic. Routing-based expert strength requires the standard
`ffn_moe_topk-<layer>` nodes and fused residual-space expert targets.

## 7. Validate the result

Run static checks after editing:

```bash
python -m compileall -q heretic_gguf
python -m heretic_gguf.cli --help
```

Run the offline selftest against the real GGUF:

```bash
heretic-gguf --config config.toml selftest
```

Set `ablate_device = "cpu"` for a GPU-free selftest. It still streams and
dequantizes the selected model weights, so allow sufficient time and RAM.

When a GPU is available, use a small smoke configuration and verify all of the
following:

1. Base-model logits are finite and greedy responses are coherent.
2. Residual collection returns exactly
   `(prompts, n_layers, n_embd)`, with no missing-layer warnings or NaNs.
3. The saved directions have shape `(n_layers, n_embd)` and are finite.
4. Each configured component changes logits when its adapter is applied.
5. `ADAPTER NONE` restores the original logits and coherent generation.
6. For routing mode, each ordinary MoE layer's histogram totals
   `top_k * prompt_tokens`; dense layers total zero. Investigate output-layer
   narrowing instead of assuming every layer must have identical counts.
7. A one-trial study completes, and its exported adapter produces sensible
   keyword-rate and KL measurements.

Finally, add the architecture to the supported-architecture documentation and
record the verified capture point, tensor mapping, quantization constraints,
and any runtime requirements.

## Can this be fully automatic?

Only partly. A safe generic helper could infer most tensor mappings from
per-layer names and shapes, eliminating repetitive specs for conventional
architectures. Explicit `ArchSpec` entries could remain as overrides for hybrid,
factorized, wide-residual, and latent-expert models.

A silent, fully automatic fallback is not safe with the information in GGUF:

- Tensor names and shapes do not prove that llama.cpp applies a tensor through
  its LoRA path.
- GGUF does not describe the runtime callback graph or whether `l_out` is a
  single residual stream.
- A finite, correctly shaped capture can still be the wrong semantic point.
- Reasoning delimiters and prefixes belong to the chat template, not the
  architecture metadata.
- Runtime workarounds and conversion aliases are exceptional by nature.

The best generalization is therefore an **opt-in, fail-closed `auto` spec**:
infer standard tensor maps, require explicit `capture_node` and
`capture_point` values for unknown architectures, validate target shapes, and
run the runtime checks above before enabling a study. Until such a mode exists,
use the small explicit registry entry above; no per-checkpoint entries are
needed.
