from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

from rlm_gym.model import (
    TinyDecoderPolicy,
    Tokenizer,
    batchify,
    choose_device,
    loss_for_batch,
    perplexity,
)
from rlm_gym.perf import append_telemetry, capture_perf_snapshot
from rlm_gym.world import RlmTask, build_world, score_response, write_dataset
from torch_worker.vendored_pytorch import require_torch, vendored_pytorch_runtime


def main() -> None:
    args = parse_args()
    torch = require_torch()
    seed_everything(torch, args.seed)

    root = Path(args.output_root).resolve()
    run_id = time.strftime("%Y%m%d-%H%M%S")
    run_root = root / "runs" / run_id
    run_root.mkdir(parents=True, exist_ok=True)
    telemetry_path = run_root / "telemetry.jsonl"

    tasks = build_world(args.seed)
    write_dataset(run_root / "dataset", tasks)
    tokenizer = Tokenizer.from_texts([part for task in tasks for part in (task.prompt, task.response)])
    device = choose_device(torch, args.device)
    model = TinyDecoderPolicy(
        torch,
        vocab_size=len(tokenizer.vocab),
        hidden_size=args.hidden_size,
        layers=args.layers,
        heads=args.heads,
        max_length=args.max_length,
    ).to(device)

    perf_before = capture_perf_snapshot(args.perf_profile)
    append_telemetry(telemetry_path, "perf_before", perf_before.to_json())
    append_telemetry(
        telemetry_path,
        "runtime",
        {
            "vendored_pytorch": vendored_pytorch_runtime().to_json(),
            "device": str(device),
            "torch_version": str(torch.__version__),
            "cuda_available": bool(torch.cuda.is_available()),
            "model_parameters": model.parameter_count(),
            "vocab_size": len(tokenizer.vocab),
        },
    )

    baseline = evaluate(torch, model, tokenizer, tasks, args.max_new_tokens, device)
    write_json(run_root / "baseline.json", baseline)
    append_telemetry(telemetry_path, "baseline", baseline["summary"])

    train_result = train_sft(
        torch=torch,
        model=model,
        tokenizer=tokenizer,
        tasks=[task for task in tasks if task.split == "train"],
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        device=device,
        telemetry_path=telemetry_path,
    )

    post = evaluate(torch, model, tokenizer, tasks, args.max_new_tokens, device)
    write_json(run_root / "post_sft.json", post)
    append_telemetry(telemetry_path, "post_sft", post["summary"])

    perf_after = capture_perf_snapshot("observe")
    append_telemetry(telemetry_path, "perf_after", perf_after.to_json())

    torch.save(
        {
            "state": model.state_dict(),
            "tokenizer": tokenizer.to_json(),
            "config": {
                "hidden_size": args.hidden_size,
                "layers": args.layers,
                "heads": args.heads,
                "max_length": args.max_length,
            },
        },
        run_root / "model.pt",
    )
    write_json(run_root / "vocab.json", tokenizer.to_json())

    summary = {
        "run_id": run_id,
        "device": str(device),
        "model_parameters": model.parameter_count(),
        "train": train_result,
        "baseline": baseline["summary"],
        "post_sft": post["summary"],
        "delta": delta_summary(baseline["summary"], post["summary"]),
        "perf_profile": {
            "request": perf_before.profile_request,
            "applied": perf_before.profile_applied,
            "error": perf_before.profile_error,
        },
    }
    write_json(run_root / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


def train_sft(
    *,
    torch: Any,
    model: TinyDecoderPolicy,
    tokenizer: Tokenizer,
    tasks: list[RlmTask],
    steps: int,
    batch_size: int,
    learning_rate: float,
    max_length: int,
    device: Any,
    telemetry_path: Path,
) -> dict[str, Any]:
    optimizer = torch.optim.AdamW(list(model.parameters()), lr=learning_rate, weight_decay=0.01)
    samples = [(task.prompt, task.response) for task in tasks]
    losses: list[float] = []
    started = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        batch_samples = [random.choice(samples) for _ in range(batch_size)]
        batch = batchify(torch, tokenizer, batch_samples, max_length=max_length, device=device)
        loss = loss_for_batch(torch, model, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        loss_value = float(loss.detach().item())
        losses.append(loss_value)
        if step == 1 or step == steps or step % max(1, steps // 10) == 0:
            append_telemetry(
                telemetry_path,
                "sft_step",
                {
                    "step": step,
                    "loss": loss_value,
                    "mean_recent_loss": statistics.fmean(losses[-20:]),
                },
            )
    elapsed = time.perf_counter() - started
    return {
        "steps": steps,
        "batch_size": batch_size,
        "elapsed_s": round(elapsed, 6),
        "steps_per_second": round(steps / elapsed, 6) if elapsed > 0 else 0.0,
        "initial_loss": round(losses[0], 6) if losses else None,
        "final_loss": round(losses[-1], 6) if losses else None,
        "mean_last_20_loss": round(statistics.fmean(losses[-20:]), 6) if losses else None,
    }


def evaluate(
    torch: Any,
    model: TinyDecoderPolicy,
    tokenizer: Tokenizer,
    tasks: list[RlmTask],
    max_new_tokens: int,
    device: Any,
) -> dict[str, Any]:
    model.eval()
    rows: list[dict[str, Any]] = []
    losses: list[float] = []
    latencies: list[float] = []
    generated_tokens: list[int] = []
    with torch.no_grad():
        for task in tasks:
            batch = batchify(
                torch,
                tokenizer,
                [(task.prompt, task.response)],
                max_length=model.max_length,
                device=device,
            )
            loss = float(loss_for_batch(torch, model, batch).detach().item())
            losses.append(loss)
            started = time.perf_counter()
            ids = generate(torch, model, tokenizer, task.prompt, max_new_tokens, device)
            latency = time.perf_counter() - started
            response = tokenizer.decode(ids)
            scored = score_response(task, response)
            scored["loss"] = round(loss, 6)
            scored["latency_s"] = round(latency, 6)
            scored["generated_tokens"] = len(ids)
            rows.append(scored)
            latencies.append(latency)
            generated_tokens.append(len(ids))
    summary = summarize_rows(rows, losses, latencies, generated_tokens)
    return {"summary": summary, "rows": rows}


def generate(
    torch: Any,
    model: TinyDecoderPolicy,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int,
    device: Any,
) -> list[int]:
    prompt_ids = tokenizer.encode(prompt, add_bos=True)
    ids = list(prompt_ids)
    output: list[int] = []
    for _ in range(max_new_tokens):
        window = ids[-model.max_length :]
        input_ids = torch.tensor([window], dtype=torch.long, device=device)
        logits = model.forward(input_ids)[0, -1]
        next_id = int(torch.argmax(logits).detach().item())
        if next_id == tokenizer.eos_id:
            break
        ids.append(next_id)
        output.append(next_id)
    return output


def summarize_rows(
    rows: list[dict[str, Any]],
    losses: list[float],
    latencies: list[float],
    generated_tokens: list[int],
) -> dict[str, Any]:
    total = len(rows)
    exact = sum(1 for row in rows if row["exact"])
    tool_shape = sum(1 for row in rows if row["tool_shape"])
    score = statistics.fmean(float(row["score"]) for row in rows) if rows else 0.0
    required = sum(int(row["required_hits"]) for row in rows)
    required_total = sum(int(row["required_total"]) for row in rows)
    token_total = sum(generated_tokens)
    latency_total = sum(latencies)
    return {
        "tasks": total,
        "exact_rate": round(exact / total, 6) if total else 0.0,
        "tool_shape_rate": round(tool_shape / total, 6) if total else 0.0,
        "required_token_rate": round(required / required_total, 6) if required_total else 0.0,
        "mean_score": round(score, 6),
        "mean_loss": round(statistics.fmean(losses), 6) if losses else None,
        "perplexity": round(perplexity(statistics.fmean(losses)), 6) if losses else None,
        "mean_latency_s": round(statistics.fmean(latencies), 6) if latencies else None,
        "tokens_per_second": round(token_total / latency_total, 6) if latency_total > 0 else 0.0,
        "splits": summarize_splits(rows),
    }


def summarize_splits(rows: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for split in sorted({str(row["split"]) for row in rows}):
        split_rows = [row for row in rows if row["split"] == split]
        total = len(split_rows)
        required = sum(int(row["required_hits"]) for row in split_rows)
        required_total = sum(int(row["required_total"]) for row in split_rows)
        output[split] = {
            "tasks": total,
            "exact_rate": round(sum(1 for row in split_rows if row["exact"]) / total, 6)
            if total
            else 0.0,
            "tool_shape_rate": round(
                sum(1 for row in split_rows if row["tool_shape"]) / total, 6
            )
            if total
            else 0.0,
            "required_token_rate": round(required / required_total, 6)
            if required_total
            else 0.0,
            "mean_score": round(statistics.fmean(float(row["score"]) for row in split_rows), 6)
            if split_rows
            else 0.0,
        }
    return output


def delta_summary(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    fields = [
        "exact_rate",
        "tool_shape_rate",
        "required_token_rate",
        "mean_score",
        "mean_loss",
        "perplexity",
        "mean_latency_s",
        "tokens_per_second",
    ]
    delta: dict[str, Any] = {}
    for field in fields:
        old = before.get(field)
        new = after.get(field)
        if not isinstance(old, (int, float)) or not isinstance(new, (int, float)):
            continue
        delta[field] = {
            "absolute": round(new - old, 6),
            "percent": round(((new - old) / old) * 100.0, 6) if old else None,
        }
    return delta


def seed_everything(torch: Any, seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the ZipML RLM micro-gym SFT loop.")
    parser.add_argument("--output-root", default="gyms/rlm-micro")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--hidden-size", type=int, default=160)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "gpu"], default="auto")
    parser.add_argument(
        "--perf-profile",
        choices=["observe", "high"],
        default="observe",
        help="Use observe for telemetry only; high requests rocm-smi high perf level if available.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
