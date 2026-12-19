# SPDX-License-Identifier: AGPL-3.0-or-later
# Fast vectorized dequantization for the quant types used by the ablatable
# tensors of the models this project targets (MXFP4, Q8_0, IQ4_XS). Layouts
# verified against ggml (ggml-common.h / ggml-quants.c) and cross-checked
# numerically against the pip `gguf` package.
#
# MXFP4 (ggml block_mxfp4): 17 bytes per 32 values = 1 E8M0 scale byte +
# 16 nibble bytes. Byte j holds value j in the LOW nibble and value j+16 in
# the HIGH nibble. Nibbles index the E2M1 LUT; value = E2M1 * 2^(e-127).
#
# IQ4_XS (ggml block_iq4_xs): 136 bytes per 256 values — see dequant_iq4_xs.

from __future__ import annotations

import numpy as np
import torch

# E2M1 values (ggml stores 2x E2M1 in kvalues_mxfp4 and compensates with the
# E8M0-to-float halving; net is exactly the OCP MXFP4 spec).
_E2M1 = torch.tensor(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
    dtype=torch.float32,
) * 0.5


# IQ4_NL kvalues LUT (ggml kvalues_iq4nl), shared by IQ4_NL/IQ4_XS.
_KVALUES_IQ4NL = torch.tensor(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=torch.float32,
)


def dequant_mxfp4(raw: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """raw: uint8 tensor (rows, 17*B) on CPU or CUDA -> (rows, 32*B) float.

    All ops are vectorized; on CUDA this is orders of magnitude faster than
    the reference numpy path (~0.1 s vs ~12 s per DeepSeek-V4 expert layer).
    """
    rows, nbytes = raw.shape
    assert nbytes % 17 == 0
    nb = nbytes // 17
    lut = _E2M1.to(raw.device)
    blocks = raw.reshape(rows, nb, 17).to(torch.int32)
    e = blocks[..., 0]
    qs = blocks[..., 1:]
    lo = lut[qs & 0x0F]
    hi = lut[qs >> 4]
    vals = torch.cat([lo, hi], dim=-1)  # (rows, nb, 32)
    scales = torch.exp2((e - 127).to(torch.float32))
    return (vals * scales[..., None]).reshape(rows, -1).to(out_dtype)


def dequant_q8_0(raw: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """raw: uint8 tensor (rows, 34*B) -> (rows, 32*B) float.
    Q8_0 block: fp16 scale + 32 int8 values."""
    rows, nbytes = raw.shape
    assert nbytes % 34 == 0
    nb = nbytes // 34
    blocks = raw.reshape(rows, nb, 34)
    d = blocks[..., :2].contiguous().view(torch.float16).squeeze(-1).to(torch.float32)
    q = blocks[..., 2:].to(torch.int8).to(torch.float32)
    return (q * d[..., None]).reshape(rows, -1).to(out_dtype)


def dequant_iq4_xs(raw: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """raw: uint8 tensor (rows, 136*B) -> (rows, 256*B) float.

    IQ4_XS block (block_iq4_xs, QK_K=256): fp16 super-block scale d (2 B) +
    uint16 scales_h (2 B) + 4 scales_l bytes + 128 nibble bytes, holding 8
    sub-blocks of 32 values. Sub-block scale =
    (nibble(scales_l) | 2 bits of scales_h << 4) - 32; values index the
    IQ4_NL kvalues LUT. Mirrors ggml dequantize_row_iq4_xs and the pip gguf
    numpy path (cross-checked numerically against both)."""
    rows, nbytes = raw.shape
    assert nbytes % 136 == 0
    nb = nbytes // 136
    blocks = raw.reshape(rows, nb, 136)
    d = blocks[..., :2].contiguous().view(torch.float16).squeeze(-1).to(torch.float32)
    scales_h = blocks[..., 2:4].contiguous().view(torch.uint16).squeeze(-1).to(torch.int32)
    scales_l = blocks[..., 4:8].to(torch.int32)
    qs = blocks[..., 8:].to(torch.int32)

    # 8 sub-block scales: low nibble from scales_l, high 2 bits from scales_h
    sl = torch.stack([scales_l & 0x0F, (scales_l >> 4) & 0x0F], dim=-1)  # (rows, nb, 4, 2)
    sl = sl.reshape(rows, nb, 8)
    sh = (scales_h[..., None] >> (2 * torch.arange(8, device=raw.device))) & 0x03
    scales = (sl | (sh << 4)) - 32  # (rows, nb, 8)
    dl = d[..., None] * scales.to(torch.float32)  # (rows, nb, 8)

    # nibbles -> kvalues LUT; per 16-byte sub-block: 16 lo nibbles then 16 hi
    lut = _KVALUES_IQ4NL.to(raw.device)
    q4 = qs.reshape(rows, nb, 8, 16)
    vals = torch.cat([lut[q4 & 0x0F], lut[q4 >> 4]], dim=-1)  # (rows, nb, 8, 32)
    return (vals * dl[..., None]).reshape(rows, -1).to(out_dtype)


def raw_tensor_bytes(np_raw: np.ndarray, device: str | torch.device) -> torch.Tensor:
    """Move an mmap-backed uint8 numpy view to a torch tensor (copying if
    needed for alignment/device)."""
    arr = np.ascontiguousarray(np_raw)
    return torch.from_numpy(arr).to(device)
