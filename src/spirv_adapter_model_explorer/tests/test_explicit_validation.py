# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock

import pytest

from spirv_adapter_model_explorer.builder import _data_graph_constant_node
from spirv_adapter_model_explorer.spirv.graphs import (
    _data_graph_operation_from_instruction,
)
from spirv_adapter_model_explorer.spirv.spirv_grammar import SpirvGrammar
from spirv_adapter_model_explorer.spirv.spirv_parser import SpirvInstruction
from spirv_adapter_model_explorer.spirv.types import (
    Definition,
    SpirvModuleModel,
)


@pytest.mark.parametrize(
    ("result_id", "result_type_id", "message"),
    [(None, 1, "missing a result ID"), (1, None, "missing a result type ID")],
)
def test_graph_operation_requires_result_ids(
    result_id, result_type_id, message
):
    instruction = SpirvInstruction(
        index=0,
        word_offset=0,
        word_count=1,
        opcode=0,
        opname="OpNop",
        operands=(),
        raw_words=(),
        result_id=result_id,
        result_type_id=result_type_id,
    )
    with pytest.raises(ValueError, match=message):
        _data_graph_operation_from_instruction(
            instruction, Mock(spec=SpirvGrammar), {}
        )


def test_graph_constant_requires_an_index():
    instruction = SpirvInstruction(
        index=0,
        word_offset=0,
        word_count=1,
        opcode=0,
        opname="OpGraphConstantARM",
        operands=(),
        raw_words=(),
        result_id=1,
        result_type_id=2,
    )
    definition = Definition(
        id=1, instruction=instruction, kind="constant", type_id=2
    )
    with pytest.raises(ValueError, match="missing its index"):
        _data_graph_constant_node(definition, Mock(spec=SpirvModuleModel))
