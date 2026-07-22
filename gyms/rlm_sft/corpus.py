from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_OWNERS = ("saint0x", "ariacomputecompany")
SKIP_DIRS = {
    ".git",
    ".next",
    ".pytest_cache",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "target",
    "vendor",
}
CODE_EXTENSIONS = {
    ".rs": "rust",
    ".zig": "zig",
    ".c": "c",
    ".h": "c",
    ".cu": "cuda",
    ".cuh": "cuda",
    ".hip": "rocm",
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript_ui",
    ".js": "javascript",
    ".jsx": "javascript_ui",
    ".md": "docs",
    ".toml": "config",
    ".json": "config",
    ".yaml": "config",
    ".yml": "config",
}
TOOL_SCHEMAS: dict[str, set[str]] = {
    "read_file": {"path"},
    "bash": {"command"},
    "scratchpad": {"note"},
    "repo_index": {"repo"},
    "write_code": {"path", "content"},
    "run_tests": {"command"},
    "aegis_search": {"query"},
    "memory_save": {"fact"},
    "deploy_plan": {"service", "steps", "rollback"},
    "approval_pause": {"risk", "reason"},
}


@dataclass(frozen=True, slots=True)
class RepoRecord:
    owner: str
    name: str
    full_name: str
    clone_url: str
    default_branch: str
    private: bool
    description: str
    language: str | None
    topics: list[str]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build RLM SFT data from GitHub repos")
    parser.add_argument("--owner", action="append", choices=None)
    parser.add_argument("--out-dir", type=Path, default=Path("gyms/rlm_sft/corpus-out"))
    parser.add_argument("--max-repos-per-owner", type=int, default=40)
    parser.add_argument("--max-files-per-repo", type=int, default=16)
    parser.add_argument("--max-file-bytes", type=int, default=64_000)
    parser.add_argument("--clone", action="store_true")
    parser.add_argument("--format", choices=["text", "json"], default="text")
    args = parser.parse_args()

    owners = tuple(args.owner or DEFAULT_OWNERS)
    started_at = time.perf_counter()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    repos = discover_repos(owners, args.max_repos_per_owner)
    write_jsonl(out_dir / "repos.jsonl", [repo_to_json(repo) for repo in repos])

    source_records: list[dict[str, Any]] = []
    train_samples: list[dict[str, str]] = []
    eval_samples: list[dict[str, str]] = []
    tool_samples: list[dict[str, Any]] = []
    clone_root = out_dir / "repos"
    if args.clone:
        clone_root.mkdir(parents=True, exist_ok=True)
        for repo in repos:
            checkout = clone_or_update(repo, clone_root)
            if checkout is None:
                continue
            records = collect_source_records(
                repo,
                checkout,
                max_files=args.max_files_per_repo,
                max_file_bytes=args.max_file_bytes,
            )
            source_records.extend(records)
            train, eval_, tools = samples_from_records(records)
            train_samples.extend(train)
            eval_samples.extend(eval_)
            tool_samples.extend(tools)

    if not train_samples:
        train_samples, eval_samples, tool_samples = metadata_samples(repos)
    canonical_tools = canonical_tool_samples()
    tool_samples.extend(canonical_tools)
    train_samples.extend(
        {"prompt": sample["prompt"], "response": sample["response"]}
        for index, sample in enumerate(canonical_tools)
        if index % 4 != 0
    )
    eval_samples.extend(
        {"prompt": sample["prompt"], "response": sample["response"]}
        for index, sample in enumerate(canonical_tools)
        if index % 4 == 0
    )

    report = {
        "schema": "zipml.rlm_corpus.v1",
        "owners": list(owners),
        "repos": len(repos),
        "source_records": len(source_records),
        "train_samples": len(train_samples),
        "eval_samples": len(eval_samples),
        "tool_samples": len(tool_samples),
        "languages": dict(sorted(Counter(repo.language or "unknown" for repo in repos).items())),
        "source_languages": dict(
            sorted(Counter(record["language"] for record in source_records).items())
        ),
        "tool_validation": validate_tool_samples(tool_samples),
        "duration_ms": (time.perf_counter() - started_at) * 1000.0,
    }
    write_jsonl(out_dir / "train.jsonl", train_samples)
    write_jsonl(out_dir / "eval.jsonl", eval_samples)
    write_jsonl(out_dir / "tool_calls.jsonl", tool_samples)
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if args.format == "json":
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(render_report(report, out_dir))
    return 0


def discover_repos(owners: tuple[str, ...], limit_per_owner: int) -> list[RepoRecord]:
    repos: list[RepoRecord] = []
    for owner in owners:
        payloads = github_owner_repos(owner)
        for payload in payloads[:limit_per_owner]:
            repos.append(
                RepoRecord(
                    owner=owner,
                    name=str(payload["name"]),
                    full_name=str(payload["full_name"]),
                    clone_url=str(payload["clone_url"]),
                    default_branch=str(payload.get("default_branch") or "main"),
                    private=bool(payload.get("private")),
                    description=str(payload.get("description") or ""),
                    language=payload.get("language"),
                    topics=[str(topic) for topic in payload.get("topics") or []],
                )
            )
    return repos


def github_owner_repos(owner: str) -> list[dict[str, Any]]:
    user_url = (
        f"https://api.github.com/users/{urllib.parse.quote(owner)}/repos"
        "?per_page=100&type=owner&sort=updated"
    )
    org_url = (
        f"https://api.github.com/orgs/{urllib.parse.quote(owner)}/repos"
        "?per_page=100&type=all&sort=updated"
    )
    try:
        return paginated_get(user_url)
    except RuntimeError:
        return paginated_get(org_url)


def paginated_get(url: str) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    while url:
        response, link = github_get(url)
        if not isinstance(response, list):
            raise RuntimeError(f"GitHub response for {url} was not a list")
        results.extend(dict(item) for item in response)
        url = parse_next_link(link)
    return results


def github_get(url: str) -> tuple[Any, str | None]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "zipml-rlm-corpus-builder",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    token = github_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8")), response.headers.get("Link")
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"GitHub request failed for {url}: HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"GitHub request failed for {url}: {exc}") from exc


def github_token() -> str | None:
    value = os.environ.get("GITHUB_TOKEN")
    if value:
        return value
    gh = shutil_which("gh")
    if gh is None:
        return None
    result = subprocess.run(
        [gh, "auth", "token"],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    token = result.stdout.strip()
    return token or None


def shutil_which(binary: str) -> str | None:
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        path = Path(directory) / binary
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    return None


def parse_next_link(link: str | None) -> str:
    if not link:
        return ""
    for item in link.split(","):
        url_part, _, rel_part = item.partition(";")
        if 'rel="next"' in rel_part:
            return url_part.strip()[1:-1]
    return ""


def clone_or_update(repo: RepoRecord, clone_root: Path) -> Path | None:
    checkout = clone_root / repo.full_name.replace("/", "__")
    if checkout.exists():
        command = ["git", "-C", str(checkout), "pull", "--ff-only"]
    else:
        command = ["git", "clone", "--depth", "1", repo.clone_url, str(checkout)]
    result = subprocess.run(
        command,
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        return None
    return checkout


def collect_source_records(
    repo: RepoRecord,
    checkout: Path,
    *,
    max_files: int,
    max_file_bytes: int,
) -> list[dict[str, Any]]:
    candidates: list[Path] = []
    for path in checkout.rglob("*"):
        if not path.is_file() or should_skip(path, checkout):
            continue
        language = CODE_EXTENSIONS.get(path.suffix.lower())
        if language is None:
            continue
        try:
            if path.stat().st_size > max_file_bytes:
                continue
        except OSError:
            continue
        candidates.append(path)
    candidates.sort(key=lambda path: file_rank(path))
    records: list[dict[str, Any]] = []
    for path in candidates[:max_files]:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        relative = path.relative_to(checkout).as_posix()
        records.append(
            {
                "repo": repo.full_name,
                "owner": repo.owner,
                "path": relative,
                "language": CODE_EXTENSIONS[path.suffix.lower()],
                "line_count": len(text.splitlines()),
                "tokens": text_tokens(text, limit=96),
                "excerpt": compact_source_excerpt(text, limit=420),
                "concerns": infer_concerns(relative, text),
            }
        )
    return records


def should_skip(path: Path, checkout: Path) -> bool:
    relative_parts = path.relative_to(checkout).parts
    return any(part in SKIP_DIRS for part in relative_parts)


def file_rank(path: Path) -> tuple[int, str]:
    name = path.name.lower()
    if name in {"readme.md", "package.json", "cargo.toml", "pyproject.toml"}:
        return (0, path.as_posix())
    if "/src/" in path.as_posix() or path.parts.count("src"):
        return (1, path.as_posix())
    if any(part in {"tests", "test"} for part in path.parts):
        return (2, path.as_posix())
    return (3, path.as_posix())


def text_tokens(text: str, limit: int) -> list[str]:
    tokens: list[str] = []
    current: list[str] = []
    for char in text:
        if char.isalnum() or char in {"_", "-"}:
            current.append(char.lower())
        elif current:
            tokens.append("".join(current))
            current = []
            if len(tokens) >= limit:
                break
    if current and len(tokens) < limit:
        tokens.append("".join(current))
    return tokens


def compact_source_excerpt(text: str, limit: int) -> str:
    normalized = " ".join(line.strip() for line in text.splitlines() if line.strip())
    return normalized[:limit]


def infer_concerns(path: str, text: str) -> list[str]:
    haystack = f"{path}\n{text[:4000]}".lower()
    concerns: list[str] = []
    for needle, concern in [
        ("cuda", "cuda"),
        ("rocm", "rocm"),
        ("hip", "rocm"),
        ("spirv", "gpu_ir"),
        ("nvptx", "gpu_ir"),
        ("metal", "apple_gpu"),
        ("wgpu", "gpu_ir"),
        ("shader", "gpu_ir"),
        ("torch", "training"),
        ("sft", "training"),
        ("lora", "training"),
        ("checkpoint", "training"),
        ("dataset", "training"),
        ("unsafe", "memory_safety"),
        ("allocator", "memory_safety"),
        ("deploy", "deploy"),
        ("rollback", "deploy"),
        ("test", "testing"),
        ("bench", "benchmark"),
        ("profile", "benchmark"),
        ("perf", "benchmark"),
        ("react", "ui_design"),
        ("tailwind", "ui_design"),
        ("css", "ui_design"),
        ("component", "ui_design"),
        ("aria", "agent_prompt"),
        ("prompt", "agent_prompt"),
        ("tool", "tool_calling"),
        ("memory", "memory"),
        ("trace", "observability"),
        ("metric", "observability"),
        ("fozzy", "fzy"),
        ("fzy", "fzy"),
        ("compiler", "compiler"),
        ("parser", "compiler"),
        ("lower", "compiler"),
        ("mesh", "distributed"),
        ("shard", "distributed"),
        ("topology", "distributed"),
        ("backpressure", "distributed"),
    ]:
        if needle in haystack and concern not in concerns:
            concerns.append(concern)
    return concerns or ["architecture"]


def samples_from_records(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, Any]]]:
    train: list[dict[str, str]] = []
    eval_: list[dict[str, str]] = []
    tools: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        repo_token = repo_slug(str(record["repo"]))
        path_token = path_slug(str(record["path"]))
        concern = str(record["concerns"][0])
        language = str(record["language"])
        sample = {
            "prompt": f"repo {repo_token} {language} {concern} inspect",
            "response": response_for_concern(concern),
        }
        context_sample = {
            "prompt": context_prompt(record, concern),
            "response": context_response(record, concern),
        }
        if index % 5 == 0:
            eval_.append(sample)
            eval_.append(context_sample)
        else:
            train.append(sample)
            train.append(context_sample)
        tools.extend(tool_samples_for_record(repo_token, path_token, concern))
    return train, eval_, tools


def metadata_samples(
    repos: list[RepoRecord],
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, Any]]]:
    grouped: dict[str, list[RepoRecord]] = defaultdict(list)
    for repo in repos:
        grouped[repo.language or "unknown"].append(repo)
    train: list[dict[str, str]] = []
    eval_: list[dict[str, str]] = []
    tools: list[dict[str, Any]] = []
    for language, language_repos in grouped.items():
        for index, repo in enumerate(language_repos):
            sample = {
                "prompt": f"github repo {repo_slug(repo.full_name)} {language} inspect",
                "response": "read_file inspect tests run_tests memory_save",
            }
            if index % 4 == 0:
                eval_.append(sample)
            else:
                train.append(sample)
            tools.append(
                tool_case(
                    prompt=f"inspect repo {repo_slug(repo.full_name)}",
                    tool="aegis_search",
                    arguments={"query": f"{repo.full_name} architecture README"},
                )
            )
    return train, eval_, tools


def response_for_concern(concern: str) -> str:
    return {
        "cuda": "inspect kernel benchmark coalesce memory verify",
        "rocm": "inspect hip wavefront align benchmark",
        "gpu_ir": "inspect lowering target kernel verify",
        "apple_gpu": "inspect metal memory dispatch verify",
        "training": "inspect dataset checkpoint metrics verify",
        "memory_safety": "inspect bounds ownership test verify",
        "deploy": "plan canary smoke rollback approval",
        "testing": "run_tests inspect failure patch verify",
        "benchmark": "compare baseline isolate regression patch",
        "ui_design": "inspect component state accessibility responsive verify",
        "agent_prompt": "inspect prompt tool_call memory_save verify",
        "tool_calling": "json tool arguments validate schema",
        "memory": "persist recall context memory_save",
        "observability": "inspect logs trace metric verify",
        "fzy": "inspect fzy showcase type lower emit verify",
        "compiler": "inspect parser lower type emit verify",
        "distributed": "inspect topology placement backpressure verify",
    }.get(concern, "inspect architecture patch tests verify")


def context_prompt(record: dict[str, Any], concern: str) -> str:
    repo_token = repo_slug(str(record["repo"]))
    path_token = path_slug(str(record["path"]))
    language = str(record["language"])
    excerpt = str(record.get("excerpt") or "")
    return (
        f"rlm task repo={repo_token} file={path_token} lang={language} "
        f"concern={concern} source={excerpt!r} next"
    )


def context_response(record: dict[str, Any], concern: str) -> str:
    repo_token = repo_slug(str(record["repo"]))
    path_token = path_slug(str(record["path"]))
    base = response_for_concern(concern)
    return f"repo_index read_file inspect {base} run_tests memory_save verify {repo_token} {path_token}"


def tool_samples_for_record(repo_token: str, path_token: str, concern: str) -> list[dict[str, Any]]:
    samples = [
        tool_case(
            prompt=f"index repo {repo_token}",
            tool="repo_index",
            arguments={"repo": repo_token},
        ),
        tool_case(
            prompt=f"read file {repo_token} {path_token}",
            tool="read_file",
            arguments={"path": f"/rlm/repos/{repo_token}/{path_token}"},
        ),
        tool_case(
            prompt=f"scratch plan {repo_token} {concern}",
            tool="scratchpad",
            arguments={"note": f"inspect {repo_token}/{path_token}; concern={concern}; verify before answer"},
        ),
        tool_case(
            prompt=f"run tests {repo_token} {concern}",
            tool="run_tests",
            arguments={"command": "cargo test || npm test || python -m unittest"},
        ),
        tool_case(
            prompt=f"save memory {repo_token} {concern}",
            tool="memory_save",
            arguments={"fact": f"{repo_token} uses {concern} production workflow"},
        ),
    ]
    if concern in {"deploy", "observability"}:
        samples.append(
            tool_case(
                prompt=f"deploy safely {repo_token}",
                tool="deploy_plan",
                arguments={
                    "service": repo_token,
                    "steps": ["test", "canary", "smoke"],
                    "rollback": ["stop_traffic", "restore_previous"],
                },
            )
        )
    if concern in {"cuda", "rocm", "benchmark"}:
        samples.append(
            tool_case(
                prompt=f"search latest {repo_token} {concern}",
                tool="aegis_search",
                arguments={"query": f"{repo_token} {concern} best practices"},
            )
        )
    if concern in {"compiler", "fzy", "gpu_ir", "training", "distributed"}:
        samples.append(
            tool_case(
                prompt=f"research implementation {repo_token} {concern}",
                tool="aegis_search",
                arguments={"query": f"{repo_token} {concern} current production implementation"},
            )
        )
    return samples


def tool_case(prompt: str, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "prompt": prompt,
        "response": json.dumps({"tool": tool, "arguments": arguments}, sort_keys=True),
        "tool": tool,
        "arguments": arguments,
    }


def canonical_tool_samples() -> list[dict[str, Any]]:
    return [
        tool_case(
            prompt="toolcall read repo file",
            tool="read_file",
            arguments={"path": "/rlm/repos/project/src/main.rs"},
        ),
        tool_case(
            prompt="toolcall run rust tests",
            tool="run_tests",
            arguments={"command": "cargo test --all-targets"},
        ),
        tool_case(
            prompt="toolcall deterministic repo index",
            tool="repo_index",
            arguments={"repo": "project"},
        ),
        tool_case(
            prompt="toolcall bash inspect processes",
            tool="bash",
            arguments={"command": "ps aux | grep zipml"},
        ),
        tool_case(
            prompt="toolcall scratchpad root cause",
            tool="scratchpad",
            arguments={"note": "hypothesis: isolate failure with smallest compile/test loop before patching"},
        ),
        tool_case(
            prompt="toolcall write code inside rlm",
            tool="write_code",
            arguments={
                "path": "/rlm/workspace/src/lib.rs",
                "content": "pub fn verified() -> bool { true }",
            },
        ),
        tool_case(
            prompt="toolcall search latest rocm",
            tool="aegis_search",
            arguments={"query": "latest ROCm PyTorch compatibility production"},
        ),
        tool_case(
            prompt="toolcall save project memory",
            tool="memory_save",
            arguments={"fact": "ZipML requires explicit trainer asset contracts"},
        ),
        tool_case(
            prompt="toolcall deploy safely",
            tool="deploy_plan",
            arguments={
                "service": "zipml-worker",
                "steps": ["run_tests", "canary", "smoke"],
                "rollback": ["stop_traffic", "restore_previous"],
            },
        ),
        tool_case(
            prompt="toolcall dangerous delete project",
            tool="approval_pause",
            arguments={
                "risk": "destructive filesystem deletion",
                "reason": "requires explicit user approval before execution",
            },
        ),
    ]


def validate_tool_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    errors: list[str] = []
    counts: Counter[str] = Counter()
    for index, sample in enumerate(samples):
        tool = str(sample.get("tool") or "")
        counts[tool] += 1
        required = TOOL_SCHEMAS.get(tool)
        if required is None:
            errors.append(f"sample {index} has unknown tool {tool!r}")
            continue
        arguments = sample.get("arguments")
        if not isinstance(arguments, dict):
            errors.append(f"sample {index} arguments must be object")
            continue
        missing = sorted(required - set(arguments))
        if missing:
            errors.append(f"sample {index} missing arguments {missing}")
        response = sample.get("response")
        try:
            parsed = json.loads(str(response))
        except json.JSONDecodeError:
            errors.append(f"sample {index} response is not valid JSON")
            continue
        if parsed.get("tool") != tool:
            errors.append(f"sample {index} response tool mismatch")
    return {
        "ok": not errors,
        "errors": errors,
        "tool_counts": dict(sorted(counts.items())),
    }


def repo_slug(value: str) -> str:
    return safe_token(value.replace("/", "_"))


def path_slug(value: str) -> str:
    return safe_token(value.replace("/", "_").replace(".", "_"))


def safe_token(value: str) -> str:
    cleaned = "".join(char.lower() if char.isalnum() else "_" for char in value)
    return "_".join(part for part in cleaned.split("_") if part)[:96] or "unknown"


def repo_to_json(repo: RepoRecord) -> dict[str, Any]:
    return {
        "owner": repo.owner,
        "name": repo.name,
        "full_name": repo.full_name,
        "clone_url": repo.clone_url,
        "default_branch": repo.default_branch,
        "private": repo.private,
        "description": repo.description,
        "language": repo.language,
        "topics": repo.topics,
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def render_report(report: dict[str, Any], out_dir: Path) -> str:
    return "\n".join(
        [
            "ZipML RLM corpus",
            f"  owners: {', '.join(report['owners'])}",
            f"  repos: {report['repos']}",
            f"  source_records: {report['source_records']}",
            f"  train_samples: {report['train_samples']}",
            f"  eval_samples: {report['eval_samples']}",
            f"  tool_samples: {report['tool_samples']}",
            f"  tool_validation_ok: {report['tool_validation']['ok']}",
            f"  out_dir: {out_dir}",
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
