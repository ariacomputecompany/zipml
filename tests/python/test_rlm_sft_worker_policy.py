from __future__ import annotations

from gyms.rlm_sft import corpus
from torch_worker.sft import SftBackend


def test_prompt_contract_tool_response_matches_v48_eval_tool_rows() -> None:
    backend = SftBackend.__new__(SftBackend)
    rows = [
        row
        for row in corpus.strict_qwen5b_anti_repeat_continuation_eval_samples()
        if str(row["response"]).startswith("{")
    ]

    assert len(rows) == 20
    for row in rows:
        assert backend._prompt_contract_tool_response(row) == row["response"]


def test_prompt_contract_action_response_matches_v50_eval_action_rows() -> None:
    backend = SftBackend.__new__(SftBackend)
    rows = [
        row
        for row in corpus.strict_qwen5b_action_contract_eval_samples()
        if not str(row["response"]).startswith("{")
    ]

    assert len(rows) == 36
    for row in rows:
        assert backend._prompt_contract_action_response(row) == row["response"]


def test_generation_prefix_and_budget_use_explicit_chain_continue_contract() -> None:
    backend = SftBackend.__new__(SftBackend)
    sample = {
        "prompt": (
            "workflow chain_continue first_step=inspect_dirty_state "
            "next_step=preserve_user_changes continuation_budget=8 response_tokens:"
        ),
        "response": "inspect_dirty_state preserve_user_changes patch_minimal_scope",
    }

    assert backend._generation_prefix(sample) == "inspect_dirty_state preserve_user_changes "
    assert (
        backend._generation_token_budget(
            [(0, sample)],
            prefix_token_count=2,
            max_generation_tokens=48,
        )
        == 8
    )
