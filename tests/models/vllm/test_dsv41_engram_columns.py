# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Chip-pair column-parallel Engram wkv projection parity and topology tests."""

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh

from vllm_torchtpu.distributed.chip_topology import ChipTopology
from vllm_torchtpu.kernels.quantized_matmul.util import xla_quantized_matmul
from vllm_torchtpu.models.vllm.deepseek_v41.common import engram_columns

WORLD = 4


def test_chip_groups_from_topology_orders_by_core_and_handles_permuted_ranks():
    # Two dual-core chips: chip 0 has devices [0, 1], chip 1 has [2, 3].
    # Permuted EP rank -> device mapping: rank 0->2, 1->1, 2->3, 3->0.
    topology = ChipTopology(chips=[[0, 1], [2, 3]], device_ids=[0, 1, 2, 3])
    groups = engram_columns.chip_groups_from_topology(topology, [2, 1, 3, 0])
    # Chip 1 maps to mesh positions (0, 2); chip 0 maps to (3, 1); sorted by min.
    assert groups == ((0, 2), (3, 1))


def test_chip_groups_rejects_single_core_chips():
    topology = ChipTopology(chips=[[0], [1]], device_ids=[0, 1])
    with pytest.raises(ValueError, match=">= 2"):
        engram_columns.chip_groups_from_topology(topology, [0, 1])


@pytest.mark.parametrize("tokens", [1, 16, 32, 64])
def test_sharded_projection_matches_replicated_xla_matmul(tokens):
    if len(jax.devices()) >= WORLD:
        _check_projection(tokens)
        return
    code = (
        "import importlib.util;"
        f"spec = importlib.util.spec_from_file_location('t', {__file__!r});"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m);"
        f"m._check_projection({tokens!r})"
    )
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"--xla_force_host_platform_device_count={WORLD}",
    )
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


def _check_projection(tokens: int):
    assert len(jax.devices()) >= WORLD
    width, out_features = 256, 512
    groups = ((0, 1), (2, 3))
    shard = out_features // 2
    rng = np.random.default_rng(7 + tokens)
    x = jnp.asarray(rng.standard_normal((WORLD, tokens, width)), jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((width, out_features)) * 20, jnp.float8_e4m3fn)
    w_scale = jnp.asarray(rng.uniform(1e-3, 2e-3, (out_features,)), jnp.float32)

    w_cols = jnp.concatenate(
        [w[:, :shard], w[:, shard:], w[:, :shard], w[:, shard:]], axis=0
    )
    s_cols = jnp.concatenate(
        [
            w_scale[None, :shard],
            w_scale[None, shard:],
            w_scale[None, :shard],
            w_scale[None, shard:],
        ],
        axis=0,
    )
    mesh = Mesh(np.array(jax.devices()[:WORLD]), (engram_columns._AXIS,))
    project = engram_columns.make_projection(mesh, groups)
    got = np.asarray(project(x.reshape(WORLD * tokens, width), w_cols, s_cols)).reshape(
        WORLD, tokens, out_features
    )
    ref = np.asarray(
        jax.jit(xla_quantized_matmul)(x.reshape(WORLD * tokens, width), w, w_scale)
    ).reshape(WORLD, tokens, out_features)
    np.testing.assert_allclose(
        got.astype(np.float32), ref.astype(np.float32), rtol=1e-2, atol=1e-2
    )
    if jax.default_backend() == "tpu":
        np.testing.assert_array_equal(got.view(np.uint16), ref.view(np.uint16))
