from __future__ import annotations

import argparse
import http.client
import json
import os
import random
import re
import urllib.request
import uuid
from urllib.error import HTTPError
from pathlib import Path

try:  # local convenience: non-empty workspace-root .env values win
    from dotenv import dotenv_values as _dotenv_values
    from dotenv import find_dotenv as _find_dotenv

    _env_path = _find_dotenv(usecwd=True)
    if _env_path:
        for _key, _value in _dotenv_values(_env_path).items():
            if _value:
                os.environ[_key] = _value
except ImportError:  # pragma: no cover - python-dotenv is optional
    pass


# Gateways such as OpenCode Go require a real client identity and a stable
# session id; generic HTTP-library user agents are rejected.
USER_AGENT = os.environ.get("LLM_USER_AGENT", "nexaloid-data-pipeline/1.0")
SESSION_ID = os.environ.get("LLM_SESSION_ID") or f"ses_nexaloid_{uuid.uuid4().hex[:12]}"


HAN_WORD = re.compile(r"^[\u3400-\u9fff]{2,10}$")


def first_field(raw: str) -> str:
    return re.split(r"[\t,， ]+", raw.strip(), maxsplit=1)[0].strip()


def read_words(root: Path, max_files: int, per_file: int, limit: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for path in sorted((root / "SogouDict" / "txt").glob("*.txt"))[:max_files]:
        taken = 0
        for raw in path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
            word = first_field(raw)
            if word not in seen and HAN_WORD.match(word):
                seen.add(word)
                out.append(word)
                taken += 1
            if taken >= per_file or len(out) >= limit:
                break
        if len(out) >= limit:
            break
    return out


def prompt(words: list[str]) -> str:
    return (
        "你是中文分词训练数据标注器。给定词表，生成 JSON，不要解释。\n"
        "格式：{\"rows\":[{\"raw\":\"未分词句子\",\"seg\":\"空格分词句子\"}]}\n"
        "要求：每个目标词必须作为一个完整分词出现；句子自然，长度 8 到 24 个汉字；"
        "不要引入敏感、色情、政治攻击内容；每个词生成 1 条。\n"
        f"词表：{json.dumps(words, ensure_ascii=False)}"
    )


def call_deepseek(api_key: str, base_url: str, model: str, words: list[str]) -> dict:
    base_url = base_url.rstrip("/")
    body = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": "只输出合法 JSON。"},
                {"role": "user", "content": prompt(words)},
            ],
            "response_format": {"type": "json_object"},
            "thinking": {"type": "disabled"},
            "temperature": 0.2,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
            "x-opencode-session": SESSION_ID,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"deepseek_http_error\t{exc.code}\t{base_url}/chat/completions\t{detail}") from exc
    except (OSError, http.client.HTTPException) as exc:
        raise RuntimeError(f"deepseek_network_error\t{exc}") from exc
    return json.loads(payload["choices"][0]["message"]["content"])


def valid_row(row: dict, targets: set[str]) -> tuple[str, str] | None:
    raw = str(row.get("raw", "")).strip()
    seg = str(row.get("seg", "")).strip()
    if not raw or not seg or "".join(seg.split()) != raw:
        return None
    if not any(word in seg.split() for word in targets):
        return None
    return raw, seg


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wordhub", type=Path, default=Path(r"G:\WordHub"))
    parser.add_argument("--out", type=Path, default=Path("data/tasks/unk_hmm/synth_sogou_deepseek.tsv"))
    parser.add_argument("--prompt-out", type=Path, default=Path("data/tasks/unk_hmm/synth_sogou_deepseek.prompt.txt"))
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--max-files", type=int, default=800)
    parser.add_argument("--per-file", type=int, default=20)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash"))
    parser.add_argument("--base-url", default=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    words = read_words(args.wordhub, args.max_files, args.per_file, args.limit)
    random.Random(args.seed).shuffle(words)
    args.prompt_out.parent.mkdir(parents=True, exist_ok=True)
    args.prompt_out.write_text(prompt(words[: args.batch_size]) + "\n", encoding="utf-8", newline="\n")

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if args.dry_run or not api_key:
        print(f"words\t{len(words)}")
        print(f"prompt\t{args.prompt_out}")
        print("skipped\tdry_run" if args.dry_run else "skipped\tDEEPSEEK_API_KEY not set")
        return 0

    rows: list[tuple[str, str]] = []
    for i in range(0, len(words), args.batch_size):
        batch = words[i : i + args.batch_size]
        data = call_deepseek(api_key, args.base_url, args.model, batch)
        targets = set(batch)
        for row in data.get("rows", []):
            if valid := valid_row(row, targets):
                rows.append(valid)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# raw\texpected segmented words"]
    lines += [f"{raw}\t{seg}" for raw, seg in rows]
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"words\t{len(words)}")
    print(f"rows\t{len(rows)}")
    print(f"wrote\t{args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
