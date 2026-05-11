from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


_SUPPORTED_SUFFIXES = {".md", ".txt", ".json"}


def _clean_text(text: str) -> str:
    lines = [line.rstrip() for line in str(text).splitlines()]
    compact: list[str] = []
    previous_blank = False
    for raw in lines:
        line = raw.strip()
        if not line:
            if previous_blank:
                continue
            compact.append("")
            previous_blank = True
            continue
        compact.append(line)
        previous_blank = False
    return "\n".join(compact).strip()


def _trim_text(text: str, max_chars: int) -> str:
    text = _clean_text(text)
    if len(text) <= max_chars:
        return text
    trimmed = text[: max_chars - 3].rsplit(" ", 1)[0].strip()
    if not trimmed:
        trimmed = text[: max_chars - 3].strip()
    return trimmed + "..."


def _infer_title_from_text(path: Path, text: str) -> tuple[str, str]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return path.stem, ""

    first = lines[0]
    body_lines = lines[1:]
    if first.startswith("#"):
        title = first.lstrip("#").strip() or path.stem
        return title, "\n".join(body_lines).strip()
    if first.lower().startswith("title:"):
        title = first.split(":", 1)[1].strip() or path.stem
        return title, "\n".join(body_lines).strip()
    return path.stem, "\n".join(lines).strip()


def _parse_json_paper(path: Path, max_summary_chars: int) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None

    title = str(payload.get("title") or path.stem).strip() or path.stem
    summary_fields = [
        payload.get("summary"),
        payload.get("abstract"),
        payload.get("notes"),
        payload.get("body"),
    ]
    summary = ""
    for field in summary_fields:
        if isinstance(field, str) and field.strip():
            summary = field
            break
    if not summary:
        return None

    keywords = payload.get("keywords") or payload.get("tags") or []
    if not isinstance(keywords, list):
        keywords = []
    return {
        "title": title,
        "summary": _trim_text(summary, max_summary_chars),
        "keywords": [str(item).strip() for item in keywords if str(item).strip()],
        "source_path": str(path),
        "source_type": "json",
    }


def _parse_text_paper(path: Path, max_summary_chars: int) -> dict[str, Any] | None:
    try:
        raw = path.read_text(encoding="utf-8")
    except Exception:
        return None
    title, body = _infer_title_from_text(path, raw)
    summary = _trim_text(body or raw, max_summary_chars)
    if not summary:
        return None

    keywords: list[str] = []
    match = re.search(r"(?im)^keywords?\s*:\s*(.+)$", raw)
    if match:
        keywords = [item.strip() for item in match.group(1).split(",") if item.strip()]

    return {
        "title": title,
        "summary": summary,
        "keywords": keywords,
        "source_path": str(path),
        "source_type": path.suffix.lstrip(".") or "text",
    }


def _parse_paper_file(path: Path, max_summary_chars: int) -> dict[str, Any] | None:
    if path.suffix == ".json":
        return _parse_json_paper(path, max_summary_chars=max_summary_chars)
    return _parse_text_paper(path, max_summary_chars=max_summary_chars)


def load_local_paper_briefs(
    paper_dir: str | Path | None,
    *,
    max_briefs: int,
    max_summary_chars: int,
) -> list[dict[str, Any]]:
    if not paper_dir:
        return []

    path = Path(paper_dir).expanduser().resolve()
    if not path.exists() or not path.is_dir():
        return []

    briefs: list[dict[str, Any]] = []
    for candidate in sorted(path.iterdir()):
        if len(briefs) >= max(0, int(max_briefs)):
            break
        if not candidate.is_file():
            continue
        if candidate.name.startswith(".") or candidate.name.upper().startswith("README"):
            continue
        if candidate.suffix.lower() not in _SUPPORTED_SUFFIXES:
            continue
        parsed = _parse_paper_file(candidate, max_summary_chars=max_summary_chars)
        if parsed is None:
            continue
        parsed["paper_id"] = candidate.stem
        briefs.append(parsed)
    return briefs

