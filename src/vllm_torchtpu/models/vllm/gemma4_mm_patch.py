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
"""Gemma 4: the data-parallel vision encoder's collectives on TPU.

With `--mm-encoder-tp-mode data`, upstream vLLM's
`Gemma4ForConditionalGeneration._dp_execute_and_gather` (v0.34.0) encodes a
different share of the images on each TP rank, then all-reduces the per-item
output lengths and all-gathers the padded outputs. It binds
`tensor_model_parallel_all_reduce` and `tensor_model_parallel_all_gather` at
module level and uses them nowhere else.

On TPU this path runs eagerly: `MMEncoderManager` skips models with encoder
capture axes, which Gemma 4 declares, so Gemma 4 encodes through
`embed_multimodal` even with `cudagraph_mm_encoder`. In
torch_tpu's eager mode a collective is deferred and fused with the ops that
produced its input, and those ops differ across ranks here. This patch rebinds
both names to wrappers that materialize the input before the collective and the
output right after it, so each collective runs in a small program of its own,
the same on every rank, including a rank with no images. Kimi-K3's
data-parallel encoder gathers the same way.
"""

from typing import TYPE_CHECKING, Optional

import torch

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = init_logger(__name__)

_GEMMA4_MM_ARCHITECTURE = "Gemma4ForConditionalGeneration"


def _synchronized_all_reduce(input_: torch.Tensor) -> torch.Tensor:
    """`tensor_model_parallel_all_reduce` between two materializations."""
    from vllm.distributed import tensor_model_parallel_all_reduce

    from vllm_torchtpu.utils import synchronize_tensors

    if torch.compiler.is_compiling():
        return tensor_model_parallel_all_reduce(input_)
    synchronize_tensors(input_)
    reduced = tensor_model_parallel_all_reduce(input_)
    synchronize_tensors(reduced)
    return reduced


def _synchronized_all_gather(input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """`tensor_model_parallel_all_gather` between two materializations.

    Gathers from a copy of `input_` in a buffer of its own shape (`fresh_buffer`),
    as Kimi-K3's encoder gather does. While compiling it is the plain all-gather:
    `synchronize_tensors` cannot be traced.
    """
    from vllm.distributed import tensor_model_parallel_all_gather

    from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

    if torch.compiler.is_compiling():
        return tensor_model_parallel_all_gather(input_, dim=dim)
    materialized = fresh_buffer(input_)
    synchronize_tensors(materialized)
    gathered = tensor_model_parallel_all_gather(materialized, dim=dim)
    synchronize_tensors(gathered)
    return gathered


def maybe_patch_gemma4_mm_dp_encoder(
    model_config: Optional["ModelConfig"] = None,
) -> bool | None:
    """Synchronize the collectives of Gemma 4's data-parallel vision encoder.

    Returns `False` for a missing or non-Gemma 4 config, so the hook stays
    eligible if a Gemma 4 model loads later.
    """
    if model_config is None or _GEMMA4_MM_ARCHITECTURE not in (
        getattr(model_config, "architectures", None) or []
    ):
        return False

    import vllm.model_executor.models.gemma4_mm as gemma4_mm

    gemma4_mm.tensor_model_parallel_all_reduce = _synchronized_all_reduce
    gemma4_mm.tensor_model_parallel_all_gather = _synchronized_all_gather
    logger.info(
        "Applied TPU patch: synchronized collectives for Gemma 4's "
        "data-parallel vision encoder."
    )
    return None
