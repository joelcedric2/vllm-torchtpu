# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the Gemma 4 data-parallel vision encoder collectives patch."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
import torch
import vllm.distributed as vllm_distributed
import vllm.model_executor.models.gemma4_mm as gemma4_mm

import vllm_torchtpu.utils as tpu_utils
from tests.tp_collective_test_utils import TPCollectiveMock
from vllm_torchtpu.models.vllm import gemma4_mm_patch

HIDDEN = 4


@pytest.fixture
def restore_gemma4_mm(monkeypatch):
    """Undo the patch's module rebinding after each test."""
    for name in (
        "tensor_model_parallel_all_reduce",
        "tensor_model_parallel_all_gather",
    ):
        monkeypatch.setattr(gemma4_mm, name, getattr(gemma4_mm, name))


@pytest.fixture
def sync_calls(monkeypatch):
    calls: list[torch.Tensor] = []
    lock = threading.Lock()

    def record(tensors=None, wait=True):
        with lock:
            calls.append(tensors)

    monkeypatch.setattr(tpu_utils, "synchronize_tensors", record)
    return calls


@pytest.mark.parametrize(
    "model_config",
    [
        None,
        SimpleNamespace(architectures=["Gemma4ForCausalLM"]),
        SimpleNamespace(architectures=["Qwen2ForCausalLM"]),
        SimpleNamespace(architectures=None),
    ],
)
def test_patch_skips_other_models(restore_gemma4_mm, model_config):
    all_reduce = gemma4_mm.tensor_model_parallel_all_reduce
    all_gather = gemma4_mm.tensor_model_parallel_all_gather

    assert gemma4_mm_patch.maybe_patch_gemma4_mm_dp_encoder(model_config) is False

    assert gemma4_mm.tensor_model_parallel_all_reduce is all_reduce
    assert gemma4_mm.tensor_model_parallel_all_gather is all_gather


def test_patch_rebinds_gemma4_collectives(restore_gemma4_mm):
    model_config = SimpleNamespace(architectures=["Gemma4ForConditionalGeneration"])

    for _ in range(2):  # Idempotent across lifecycle stages.
        assert gemma4_mm_patch.maybe_patch_gemma4_mm_dp_encoder(model_config) is None

    assert (
        gemma4_mm.tensor_model_parallel_all_reduce
        is gemma4_mm_patch._synchronized_all_reduce
    )
    assert (
        gemma4_mm.tensor_model_parallel_all_gather
        is gemma4_mm_patch._synchronized_all_gather
    )


def test_all_gather_materializes_input_and_output(monkeypatch, sync_calls):
    events: list[str] = []
    gathered = torch.arange(8.0).reshape(4, 2)
    seen: list[torch.Tensor] = []

    def fake_all_gather(x, dim=-1):
        events.append(f"gather(dim={dim}) after {len(sync_calls)} syncs")
        seen.append(x)
        return gathered

    monkeypatch.setattr(
        vllm_distributed, "tensor_model_parallel_all_gather", fake_all_gather
    )
    base = torch.arange(12.0).reshape(6, 2)
    view = base[1:3]

    out = gemma4_mm_patch._synchronized_all_gather(view, dim=0)

    assert out is gathered
    assert events == ["gather(dim=0) after 1 syncs"]
    # The gather reads a fresh copy of the view, materialized first.
    assert seen[0] is not view
    assert seen[0].is_contiguous()
    torch.testing.assert_close(seen[0], view)
    assert sync_calls == [seen[0], gathered]


def test_all_reduce_materializes_input_and_output(monkeypatch, sync_calls):
    reduced = torch.tensor([3, 4])

    def fake_all_reduce(x):
        assert sync_calls == [x]
        return reduced

    monkeypatch.setattr(
        vllm_distributed, "tensor_model_parallel_all_reduce", fake_all_reduce
    )
    local = torch.tensor([3, 0])

    assert gemma4_mm_patch._synchronized_all_reduce(local) is reduced
    assert sync_calls == [local, reduced]


def test_collectives_skip_sync_while_compiling(monkeypatch, sync_calls):
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(
        vllm_distributed, "tensor_model_parallel_all_gather", lambda x, dim=-1: x
    )
    monkeypatch.setattr(
        vllm_distributed, "tensor_model_parallel_all_reduce", lambda x: x
    )
    x = torch.ones(2, 2)

    assert gemma4_mm_patch._synchronized_all_gather(x, dim=0) is x
    assert gemma4_mm_patch._synchronized_all_reduce(x) is x
    assert sync_calls == []


def _item_output(index: int, num_tokens: int) -> torch.Tensor:
    return torch.full((num_tokens, HIDDEN), float(index + 1))


def _fake_gemma4(token_counts: list[int]) -> SimpleNamespace:
    """The attributes upstream `_dp_execute_and_gather` reads from `self`."""
    return SimpleNamespace(
        get_encoder_cudagraph_item_specs=lambda kw: [
            SimpleNamespace(input_size=4 * n) for n in kw["tokens"]
        ],
        select_encoder_cudagraph_items=lambda kw, idx: {
            "indices": list(idx),
            "tokens": [kw["tokens"][i] for i in idx],
        },
        parameters=lambda: iter([torch.empty(0)]),
        config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=HIDDEN)),
        model_dtype=torch.float32,
    )


def _process(local_kwargs: dict) -> list[torch.Tensor]:
    return [
        _item_output(i, n)
        for i, n in zip(local_kwargs["indices"], local_kwargs["tokens"], strict=True)
    ]


@pytest.mark.parametrize("token_counts", [[5, 1, 3, 2, 4], [3]])
def test_dp_execute_and_gather_through_patch(
    monkeypatch, restore_gemma4_mm, sync_calls, token_counts
):
    """Two TP ranks run upstream's DP gather with the patched collectives.

    With one item, rank 1 encodes nothing but still joins both collectives.
    """
    tp_size = 2
    mock = TPCollectiveMock(tp_size)
    monkeypatch.setattr(
        vllm_distributed, "tensor_model_parallel_all_reduce", mock.all_reduce
    )
    monkeypatch.setattr(
        vllm_distributed, "tensor_model_parallel_all_gather", mock.all_gather
    )
    monkeypatch.setattr(
        gemma4_mm, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    monkeypatch.setattr(
        gemma4_mm, "get_tensor_model_parallel_rank", lambda: mock.rank.value
    )
    gemma4_mm_patch.maybe_patch_gemma4_mm_dp_encoder(
        SimpleNamespace(architectures=["Gemma4ForConditionalGeneration"])
    )
    fake_self = _fake_gemma4(token_counts)
    results: list[list[torch.Tensor] | None] = [None] * tp_size
    errors: list[BaseException] = []

    dp_execute_and_gather = (
        gemma4_mm.Gemma4ForConditionalGeneration._dp_execute_and_gather
    )

    def run(rank: int) -> None:
        mock.rank.value = rank
        try:
            results[rank] = dp_execute_and_gather(
                fake_self, {"tokens": token_counts}, _process
            )
        except BaseException as e:  # noqa: BLE001 - re-raised below
            errors.append(e)

    threads = [threading.Thread(target=run, args=(r,)) for r in range(tp_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not errors, errors

    assert mock.calls == {"all_reduce": 1, "all_gather": 1, "reduce_scatter": 0}
    # Each rank materializes the input and output of both collectives.
    assert len(sync_calls) == 4 * tp_size
    for outputs in results:
        assert outputs is not None
        assert len(outputs) == len(token_counts)
        for index, (output, num_tokens) in enumerate(
            zip(outputs, token_counts, strict=True)
        ):
            torch.testing.assert_close(output, _item_output(index, num_tokens))
