"""Reconstructed on 2026-12-14 from surviving outputs and notes; the original script was lost. NOT re-run after reconstruction (the TRELLIS environment no longer exists).

Route xFormers memory-efficient attention through PyTorch SDPA (for sm_120 GPUs).

Environment variables (set before TRELLIS is imported):
    ATTN_BACKEND=xformers   # TRELLIS then calls xformers.ops.memory_efficient_attention,
                            # which this module replaces
    SPCONV_ALGO=native

Usage:
    import sm120_patch      # first import, before anything from `trellis`

Why this exists
---------------
The xformers 0.0.35 wheel for CUDA 12.8 ships no kernels for Blackwell (sm_120,
e.g. RTX 5070 Ti), and flash-attn was not usable either. TRELLIS's sparse
attention only accepts the 'xformers' or 'flash_attn' backends
(trellis/modules/sparse/__init__.py, ``__from_env``), so we keep
ATTN_BACKEND=xformers and swap the xformers entry point for an implementation
built on ``torch.nn.functional.scaled_dot_product_attention``, which PyTorch
2.11+cu128 supports natively on sm_120.

How TRELLIS calls xformers (microsoft/TRELLIS @ main)
----------------------------------------------------
* trellis/modules/attention/full_attn.py (``scaled_dot_product_attention``):
  ``xops.memory_efficient_attention(q, k, v)`` with q/k/v of shape [N, L, H, C].
* trellis/modules/sparse/attention/full_attn.py
  (``sparse_scaled_dot_product_attention``): all tokens packed into one
  sequence, q/k/v of shape [1, T, H, C], plus
  ``xops.fmha.BlockDiagonalMask.from_seqlens(q_seqlen, kv_seqlen)``; the query
  and key/value block lengths can differ (cross attention).
* trellis/modules/sparse/attention/windowed_attn.py and serialized_attn.py:
  either no mask with [B, N, H, C] inputs (all windows the same size), or
  [1, M, H, C] inputs plus ``BlockDiagonalMask.from_seqlens(seq_lens)``.

The BlockDiagonalMask trap
--------------------------
Never call ``BlockDiagonalMask.materialize()`` here. In the windowed path, M is
the total number of voxels; a dense [1, H, M, M] mask is O(M^2). With
complex or perturbed inputs a single call tried to allocate ~49 GB on a 16 GB
card that also drives the display; the driver fell back to system memory and
the whole Windows host froze. Instead, each diagonal block is sliced out and
attended separately, so peak memory is bounded by the largest block
(at most window_size^3 tokens in the windowed path).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
import xformers.ops as xops

# Same access path TRELLIS uses (windowed_attn.py: xops.fmha.BlockDiagonalMask).
BlockDiagonalMask = xops.fmha.BlockDiagonalMask

_ORIGINAL_MEA = getattr(xops, "memory_efficient_attention", None)
_PATCHED = False


def _sdpa_bmhk(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
               scale: Optional[float], attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """SDPA on xformers-layout tensors: [B, M, H, K] in, [B, M, H, Kv] out."""
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        attn_mask=attn_mask, dropout_p=0.0, scale=scale,
    )
    return out.transpose(1, 2)


def _block_diagonal_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                         bias: "BlockDiagonalMask", scale: Optional[float]) -> torch.Tensor:
    """Attend each diagonal block on its own; never builds the dense mask.

    Block boundaries come from ``bias.q_seqinfo.seqstart_py`` and
    ``bias.k_seqinfo.seqstart_py`` (prefix sums starting at 0, see
    xformers/ops/fmha/attn_bias.py ``_SeqLenInfo``).
    """
    if q.shape[0] != 1:
        raise ValueError(f"BlockDiagonalMask expects batch size 1 (packed sequences), got {q.shape[0]}")
    q_starts = list(bias.q_seqinfo.seqstart_py)
    k_starts = list(bias.k_seqinfo.seqstart_py)
    if len(q_starts) != len(k_starts):
        raise ValueError("BlockDiagonalMask has different numbers of query and key blocks")
    if q_starts[-1] != q.shape[1] or k_starts[-1] != k.shape[1]:
        raise ValueError(
            f"BlockDiagonalMask covers q={q_starts[-1]}, kv={k_starts[-1]} tokens, "
            f"but tensors have q={q.shape[1]}, kv={k.shape[1]}")

    out = q.new_empty(q.shape[0], q.shape[1], q.shape[2], v.shape[3])
    for i in range(len(q_starts) - 1):
        qs, qe = q_starts[i], q_starts[i + 1]
        ks, ke = k_starts[i], k_starts[i + 1]
        if qe == qs:
            continue
        if ke == ks:
            # xformers would produce an all -inf row; TRELLIS never creates empty blocks.
            raise ValueError(f"Block {i} has queries but no keys")
        out[:, qs:qe] = _sdpa_bmhk(q[:, qs:qe], k[:, ks:ke], v[:, ks:ke], scale)
    return out


def memory_efficient_attention_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias=None,
    p: float = 0.0,
    scale: Optional[float] = None,
    *,
    op=None,
    output_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Drop-in replacement for ``xformers.ops.memory_efficient_attention``.

    The signature mirrors xformers 0.0.35 (xformers/ops/fmha/__init__.py).
    Supported: 3-D [B, M, K] or 4-D [B, M, H, K] inputs; ``attn_bias`` of
    None, exactly ``BlockDiagonalMask`` (the only bias type TRELLIS uses), or
    an additive tensor broadcastable to [B, H, Mq, Mk]. Anything else raises
    instead of silently computing the wrong thing. ``op`` is ignored.
    """
    if p != 0.0:
        raise NotImplementedError("sm120_patch: dropout (p != 0) is not supported; TRELLIS inference uses p=0")

    squeeze_heads = query.dim() == 3
    if squeeze_heads:  # [B, M, K] means H=1 in xformers
        query, key, value = query.unsqueeze(2), key.unsqueeze(2), value.unsqueeze(2)
    if query.dim() != 4:
        raise NotImplementedError(f"sm120_patch: expected 3-D or 4-D inputs, got {query.dim()}-D")

    if attn_bias is None:
        out = _sdpa_bmhk(query, key, value, scale)
    elif type(attn_bias) is BlockDiagonalMask:
        # Exact type on purpose: subclasses (causal, padded, ...) mean something else.
        out = _block_diagonal_sdpa(query, key, value, attn_bias, scale)
    elif isinstance(attn_bias, torch.Tensor):
        out = _sdpa_bmhk(query, key, value, scale, attn_mask=attn_bias.to(query.dtype))
    else:
        raise NotImplementedError(
            f"sm120_patch: attn_bias of type {type(attn_bias).__name__} is not supported")

    if squeeze_heads:
        out = out.squeeze(2)
    if output_dtype is not None:
        out = out.to(output_dtype)
    return out


def apply() -> None:
    """Install the replacement (idempotent)."""
    global _PATCHED
    if _PATCHED:
        return
    xops.memory_efficient_attention = memory_efficient_attention_sdpa
    if hasattr(xops, "fmha"):
        xops.fmha.memory_efficient_attention = memory_efficient_attention_sdpa
    _PATCHED = True
    print("[sm120_patch] xformers.ops.memory_efficient_attention -> torch SDPA "
          "(BlockDiagonalMask handled block by block)")


def restore() -> None:
    """Undo ``apply()`` (used by tests)."""
    global _PATCHED
    if _ORIGINAL_MEA is not None:
        xops.memory_efficient_attention = _ORIGINAL_MEA
        if hasattr(xops, "fmha"):
            xops.fmha.memory_efficient_attention = _ORIGINAL_MEA
    _PATCHED = False


apply()
