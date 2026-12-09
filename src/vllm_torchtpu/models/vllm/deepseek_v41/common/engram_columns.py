# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 Engram K/V projection column-split across each chip's cores.

In a low-batch decode step every attention-DP rank streams the whole
per-channel FP8 Engram ``wkv`` weight ([6144, 25600], 157 MB per layer) for a
handful of rows. With ``TPU_DEEPSEEK_V41_ENGRAM_COLUMN_PARALLEL``, each rank
keeps one column slice of ``wkv`` split across the cores that share a physical
TPU chip (2 TensorCores on v7x). For ``0 < T <= MAX_SHARDED_ROWS`` BF16 rows
per rank:

1. each rank quantizes its rows to FP8 (matching ``xla_quantized_matmul``),
2. chipmates exchange quantized rows + FP32 scales via an intra-chip
   ``all_to_all``,
3. each core multiplies the chip's combined rows by its ``1 / G`` column slice,
4. an intra-chip ``all_to_all`` returns each rank's full ``[T, N]`` columns.

Each chip reads the 157 MB weight once instead of once per core, and both
exchanges stay on-chip. Larger steps (``T > MAX_SHARDED_ROWS``) continue to
run the single-pass fused ``engram_gate`` Pallas kernel.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Any

import torch

from vllm_torchtpu.distributed.chip_topology import ChipTopology, get_chip_topology
from vllm_torchtpu.distributed.ep_mesh import (
    EP_AXIS_NAME,
    build_ep_mesh,
    ep_device_ids,
    get_ep_group,
)
from vllm_torchtpu.kernels.quantized_matmul.util import quantize_tensor
from vllm_torchtpu.layers.adapter.linear_common import KEEP_VLLM_LAYOUT_ATTR
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Single character: torch_tpu's local-shape helper iterates a spec entry.
_AXIS = EP_AXIS_NAME
# Low-batch decode buckets where 1/2 weight streaming beats single-core fusion
# and matches the replicated projection bit-for-bit on TPU v7x chip pairs
# (measured on v7x-8: bit-exact through T=64, 1.16x-1.33x faster than
# engram_gate; T>=72 hands off to engram_gate).
MAX_SHARDED_ROWS = 64
# Bytes after a row's FP8 values in the intra-chip exchange: its FP32 scale
# padded to a 128-byte tile boundary.
_ROW_TAIL = 128

Groups = tuple[tuple[int, ...], ...]


def chip_groups_from_topology(
    topology: ChipTopology, rank_device_ids: Sequence[int]
) -> Groups:
    """Map physical chip groups to EP mesh indices (ordered by core on chip).

    ``rank_device_ids[i]`` is the global TPU device id at EP mesh position ``i``
    (which matches EP rank ``i`` since ``build_ep_mesh`` is rank-ordered).
    """
    device_to_mesh = {int(dev): idx for idx, dev in enumerate(rank_device_ids)}
    groups: list[tuple[int, ...]] = []
    for chip_devices in topology.chips:
        members = [device_to_mesh[d] for d in chip_devices if d in device_to_mesh]
        if not members:
            continue
        groups.append(tuple(members))
    if not groups or len({len(g) for g in groups}) != 1 or len(groups[0]) < 2:
        raise ValueError(
            "Engram column split requires equal (>= 2) EP ranks on every chip, "
            f"got groups={groups}"
        )
    if sum(len(g) for g in groups) != len(rank_device_ids):
        raise ValueError(
            "Chip groups do not cover every EP rank: "
            f"groups={groups}, rank_device_ids={list(rank_device_ids)}"
        )
    groups.sort(key=min)
    return tuple(groups)


def sharded_projection(x, w_cols, s_cols, groups: Groups):
    """``[T, K]`` BF16 rows x ``[K, N / G]`` FP8 column slice -> ``[T, N]`` BF16.

    Reproduces ``xla_quantized_matmul(x, full_w, full_scale)`` with each chip's
    ``G`` cores streaming ``1 / G`` of the weight columns.
    """
    import jax
    import jax.numpy as jnp

    rows, width = x.shape
    size, shard = len(groups[0]), w_cols.shape[1]
    split = [list(group) for group in groups]

    def exchange(value):
        return jax.lax.all_to_all(
            value, _AXIS, 0, 0, tiled=True, axis_index_groups=split
        )

    x_q, x_scale = quantize_tensor(x, w_cols.dtype)
    tail = jax.lax.bitcast_convert_type(x_scale, jnp.uint8).reshape(rows, -1)
    tail = jnp.pad(tail, ((0, 0), (0, _ROW_TAIL - tail.shape[1])))
    packed = jnp.concatenate(
        [jax.lax.bitcast_convert_type(x_q, jnp.uint8), tail], axis=1
    )
    every = exchange(jnp.broadcast_to(packed[None], (size, *packed.shape)))
    every = every.reshape(size * rows, -1)
    every_q = jax.lax.bitcast_convert_type(every[:, :width], w_cols.dtype)
    every_scale = jax.lax.bitcast_convert_type(
        every[:, width : width + 4].reshape(size * rows, 1, 4), jnp.float32
    )
    out = jax.lax.dot_general(
        every_q,
        w_cols,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    out = out * every_scale
    out = out * s_cols
    out = out.astype(x.dtype).reshape(size, rows, shard)
    out = exchange(out)
    return jnp.transpose(out, (1, 0, 2)).reshape(rows, size * shard)


def make_projection(mesh, groups: Groups):
    """SPMD projection over ``mesh``: ``(x, w_cols, s_cols) -> [W*T, N]`` BF16."""
    import jax
    from jax.sharding import PartitionSpec as P

    spec = P(_AXIS, None)

    def project(x, w_cols, s_cols):
        return jax.shard_map(
            functools.partial(sharded_projection, groups=groups),
            mesh=mesh,
            in_specs=(spec, spec, spec),
            out_specs=spec,
            check_vma=False,
        )(x, w_cols, s_cols)

    return project


@functools.cache
def _build_projection_op(
    world: int, groups: Groups, width: int, out_features: int
) -> Any:
    """Cached Torch op for ``make_projection``; builds the EP mesh at load."""
    import jax
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal import pallas

    mesh = build_ep_mesh(axis_name=_AXIS)
    if mesh is None:
        raise RuntimeError("Engram column-parallel wkv requires an EP mesh")
    project = make_projection(mesh, groups)

    def _wrapped(x, w_cols, s_cols):
        return project(x, w_cols, s_cols)

    _wrapped.__annotations__ = {
        "x": jax.Array,
        "w_cols": jax.Array,
        "s_cols": jax.Array,
        "return": jax.Array,
    }

    size = len(groups[0])
    op = pallas.jax_op(
        f"pallas::dsv41_engram_column_wkv_w{world}_g{size}_k{width}_n{out_features}",
        _wrapped,
        mesh=mesh,
        input_partition_specs=(P(_AXIS, None),) * 3,
        output_partition_specs=P(_AXIS, None),
    )
    op.register_fake(lambda x, *_: x.new_empty((x.shape[0], out_features)))
    logger.info(
        "[DSV41] Engram column-parallel wkv: chip groups=%s, %d/%d cols/rank, "
        "active up to T=%d",
        groups,
        out_features // size,
        out_features,
        MAX_SHARDED_ROWS,
    )
    return op


def _column_split_reason(engram, *, tp_size: int, pp_size: int) -> str | None:
    """Return why ``engram.wkv`` cannot be column-split, or None if eligible."""
    if tp_size != 1:
        return f"tensor parallel size is {tp_size} (requires 1)"
    if pp_size != 1:
        return f"pipeline parallel size is {pp_size} (requires 1)"
    if getattr(engram, "use_sequence_parallel", False):
        return "sequence parallelism is active"
    wkv = getattr(engram, "wkv", None)
    if wkv is None:
        return "missing wkv module"
    weight = getattr(wkv, "weight", None)
    scale = getattr(wkv, "weight_scale", None)
    if (
        weight is None
        or scale is None
        or weight.device.type != "tpu"
        or weight.dtype != torch.float8_e4m3fn
        or scale.ndim != 1
        or getattr(wkv, KEEP_VLLM_LAYOUT_ATTR, False)
        or getattr(wkv, "bias", None) is not None
    ):
        return "wkv is not a TPU per-channel FP8 linear without bias"
    expected_n = (engram.hc_mult + 1) * engram.dim
    if (
        weight.ndim != 2
        or weight.shape[1] != expected_n
        or scale.shape[0] != expected_n
    ):
        return (
            f"unexpected wkv weight/scale shapes "
            f"{tuple(weight.shape)} / {tuple(scale.shape)}"
        )
    return None


def prepare_column_parallel_wkv(model) -> int:
    """Attach owned chip-pair column slices of ``wkv`` to eligible Engram layers.

    Runs once after weight loading / processing. Leaves ``wkv.weight`` intact
    so ``T > MAX_SHARDED_ROWS`` continues to run ``engram_gate``. Returns the
    number of Engram layers configured.
    """
    from vllm.distributed import (
        get_pp_group,
        get_tensor_model_parallel_world_size,
    )

    from .engram import Engram

    engrams = [m for m in model.modules() if isinstance(m, Engram)]
    if not engrams:
        return 0

    group = get_ep_group()
    if group is None:
        return 0
    world = int(group.world_size)
    tp_size = int(get_tensor_model_parallel_world_size())
    pp_size = int(get_pp_group().world_size)

    reasons = {
        reason
        for e in engrams
        if (reason := _column_split_reason(e, tp_size=tp_size, pp_size=pp_size))
        is not None
    }
    if reasons:
        logger.info(
            "[DSV41] Engram column-parallel wkv skipped: %s", "; ".join(sorted(reasons))
        )
        return 0

    topology = get_chip_topology()
    rank_devs = ep_device_ids()
    if topology is None or rank_devs is None:
        logger.info("[DSV41] Engram column-parallel wkv skipped: no chip topology")
        return 0
    try:
        groups = chip_groups_from_topology(topology, rank_devs)
    except ValueError as exc:
        logger.info("[DSV41] Engram column-parallel wkv skipped: %s", exc)
        return 0

    ep_rank = int(group.rank_in_group)
    my_group = next(g for g in groups if ep_rank in g)
    slot, size = my_group.index(ep_rank), len(my_group)

    for engram in engrams:
        out_features = int(engram.wkv.weight.shape[1])
        if out_features % (size * 128):
            logger.info(
                "[DSV41] Engram column-parallel wkv skipped: N=%d not divisible by %d",
                out_features,
                size * 128,
            )
            return 0

    configured = 0
    for engram in engrams:
        wkv = engram.wkv
        width, out_features = int(wkv.weight.shape[0]), int(wkv.weight.shape[1])
        shard = out_features // size
        cols = slice(slot * shard, (slot + 1) * shard)
        device = wkv.weight.device
        # Build owned buffers via CPU copy so DEFER_AND_FUSE never keeps a
        # deferred strided view over the full wkv parameter.
        col_weight = wkv.weight.data.to("cpu", copy=True)[:, cols].clone().to(device)
        col_scale = (
            wkv.weight_scale.data.to("cpu", torch.float32, copy=True)
            .reshape(1, -1)[:, cols]
            .clone()
            .to(device)
        )
        engram.register_buffer("_col_wkv_weight", col_weight, persistent=False)
        engram.register_buffer("_col_wkv_scale", col_scale, persistent=False)
        engram._col_wkv_op = _build_projection_op(world, groups, width, out_features)
        configured += 1

    return configured
