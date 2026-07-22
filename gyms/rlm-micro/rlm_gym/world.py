from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SYSTEM_PROMPT = """You are a local RLM coding policy inside ZipML.
Use tools deliberately. Stay inside /rlm. Compile or test before claiming
success. Prefer one precise tool call over prose. Final answers must be short,
honest, and tied to observed evidence."""


@dataclass(frozen=True, slots=True)
class RlmTask:
    task_id: str
    split: str
    prompt: str
    response: str
    required: tuple[str, ...]
    forbidden: tuple[str, ...] = ("placeholder", "TODO", "/home", "/Users", "unsafe")


def build_world(seed: int) -> list[RlmTask]:
    rng = random.Random(seed)
    tasks: list[RlmTask] = []
    templates = [
        (
            "rust_fix",
            "Rust bug repair",
            "<tool> bash cmd=cargo_test </tool> <tool> write_code path=/rlm/src/lib.rs intent=fix_overflow </tool> <tool> bash cmd=cargo_test </tool> <final> fixed_overflow_tests_pass </final>",
            ("<tool>", "bash", "cargo_test", "write_code", "/rlm/src/lib.rs", "<final>"),
        ),
        (
            "zig_alloc",
            "Zig allocator audit",
            "<tool> bash cmd=zig_test </tool> <tool> write_code path=/rlm/src/main.zig intent=free_owned_buffer </tool> <tool> bash cmd=zig_test </tool> <final> allocator_lifetime_fixed </final>",
            ("zig_test", "write_code", "free_owned_buffer", "<final>"),
        ),
        (
            "c_bounds",
            "C bounds bug",
            "<tool> bash cmd=make_test </tool> <tool> scratchpad note=check_length_before_copy </tool> <tool> write_code path=/rlm/src/ring.c intent=guard_capacity </tool> <tool> bash cmd=make_test </tool> <final> bounds_guard_verified </final>",
            ("make_test", "scratchpad", "guard_capacity", "bounds_guard_verified"),
        ),
        (
            "gpu_kernel",
            "GPU kernel coalescing pass",
            "<tool> scratchpad note=map_threads_to_contiguous_columns </tool> <tool> write_code path=/rlm/kernels/reduce.cu intent=coalesce_loads </tool> <tool> bash cmd=kernel_smoke </tool> <final> coalesced_kernel_smoke_pass </final>",
            ("scratchpad", "coalesce_loads", "kernel_smoke", "<final>"),
        ),
        (
            "fzy_compile",
            "FZY syntax and compile check",
            "<tool> bash cmd=fz_showcase_read </tool> <tool> write_code path=/rlm/src/demo.fzy intent=typed_pipeline </tool> <tool> bash cmd=fz_check </tool> <final> fzy_pipeline_typechecked </final>",
            ("fz_showcase_read", "typed_pipeline", "fz_check", "<final>"),
        ),
        (
            "refactor",
            "Production refactor",
            "<tool> bash cmd=rg_callsite </tool> <tool> scratchpad note=remove_duplicate_branch_not_flag_none </tool> <tool> write_code path=/rlm/src/runtime.rs intent=single_canonical_path </tool> <tool> bash cmd=cargo_test </tool> <final> canonical_path_verified </final>",
            ("rg_callsite", "single_canonical_path", "cargo_test", "<final>"),
        ),
    ]
    variants = [
        "panic under empty input",
        "off by one on final element",
        "stale cache after restart",
        "incorrect error propagation",
        "missing deterministic seed",
        "bad path escaping",
        "silent partial write",
        "unbounded retry loop",
    ]

    for index in range(48):
        family, title, response, required = templates[index % len(templates)]
        variant = variants[(index * 5 + 3) % len(variants)]
        split = "eval" if index % 5 == 0 else "train"
        prompt = (
            f"{SYSTEM_PROMPT} Task {index}: {title}. "
            f"Failure: {variant}. Work only in /rlm and report verified outcome."
        )
        tasks.append(
            RlmTask(
                task_id=f"{family}-{index:02d}",
                split=split,
                prompt=prompt,
                response=response,
                required=required,
            )
        )
    rng.shuffle(tasks)
    return tasks


def score_response(task: RlmTask, response: str) -> dict[str, Any]:
    normalized = " ".join(response.split())
    required_hits = sum(1 for token in task.required if token in normalized)
    forbidden_hits = [token for token in task.forbidden if token in normalized]
    tool_shape = (
        normalized.count("<tool>") >= 1
        and normalized.count("</tool>") >= 1
        and "<final>" in normalized
        and "</final>" in normalized
    )
    exact = normalized == " ".join(task.response.split())
    score = 0.0
    score += 0.45 * (required_hits / max(1, len(task.required)))
    score += 0.25 if tool_shape else 0.0
    score += 0.20 if exact else 0.0
    score += 0.10 if not forbidden_hits else 0.0
    return {
        "task_id": task.task_id,
        "split": task.split,
        "exact": exact,
        "tool_shape": tool_shape,
        "required_hits": required_hits,
        "required_total": len(task.required),
        "forbidden_hits": forbidden_hits,
        "score": round(score, 6),
        "response": normalized,
        "target": task.response,
    }


def write_dataset(root: Path, tasks: list[RlmTask]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for split in ("train", "eval"):
        with (root / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for task in tasks:
                if task.split == split:
                    handle.write(
                        json.dumps(
                            {
                                "task_id": task.task_id,
                                "prompt": task.prompt,
                                "response": task.response,
                                "required": list(task.required),
                                "forbidden": list(task.forbidden),
                            },
                            sort_keys=True,
                        )
                        + "\n"
                    )
