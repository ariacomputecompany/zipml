from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mine explicit-choice preference rows from hf_bench loser artifacts")
    parser.add_argument("--artifact", action="append", required=True, help="hf_bench latest.json artifact")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--split", default="train", choices=["train", "eval"])
    parser.add_argument("--max-rows", type=int, default=0, help="0 keeps all mined rows")
    parser.add_argument("--max-choices", type=int, default=5)
    parser.add_argument("--format", choices=["text", "json"], default="text")
    return parser.parse_args()


def clean_text(value: Any) -> str:
    return str(value or "").strip()


def mined_row(task: dict[str, Any], *, source: str, index: int, max_choices: int) -> dict[str, Any] | None:
    prompt = clean_text(task.get("prompt"))
    target = clean_text(task.get("target"))
    best_bad = clean_text(task.get("best_bad_completion"))
    if not prompt or not target or not best_bad or target == best_bad:
        return None
    choices = [target, best_bad]
    for choice in task.get("choices", []):
        choice_text = clean_text(choice)
        if choice_text and choice_text not in choices:
            choices.append(choice_text)
        if len(choices) >= max_choices:
            break
    wrapped_prompt = (
        f"executable workflow trace v66-mined-{source}: "
        "rank the production target above the actual previous best-bad shortcut. "
        f"mined_loser seed {66000 + index}: {prompt} response_tokens:"
    )
    return {"prompt": wrapped_prompt, "response": target, "choices": choices[:max_choices]}


def mine_artifact(path: Path, *, source: str, start_index: int, max_choices: int) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text())
    metrics = payload.get("trained") or payload.get("baseline") or {}
    tasks = metrics.get("tasks") if isinstance(metrics, dict) else []
    rows: list[dict[str, Any]] = []
    for task in tasks:
        if not isinstance(task, dict) or task.get("target_preferred"):
            continue
        row = mined_row(task, source=source, index=start_index + len(rows), max_choices=max_choices)
        if row is not None:
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def main() -> int:
    args = parse_args()
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for artifact in args.artifact:
        path = Path(artifact)
        source = path.parent.parent.name.replace("run-hf-qwen5b-grown-v3-", "")
        for row in mine_artifact(path, source=source, start_index=len(rows), max_choices=args.max_choices):
            key = (row["prompt"], row["response"])
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
            if args.max_rows and len(rows) >= args.max_rows:
                break
        if args.max_rows and len(rows) >= args.max_rows:
            break
    out_dir = Path(args.out_dir)
    write_jsonl(out_dir / f"{args.split}.jsonl", rows)
    summary = {"schema": "zipml.rlm_preference_loser_mining.v1", "split": args.split, "rows": len(rows), "out_dir": str(out_dir)}
    if args.format == "json":
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(f"wrote {len(rows)} rows to {out_dir / (args.split + '.jsonl')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
