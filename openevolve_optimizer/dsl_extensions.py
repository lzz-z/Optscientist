"""Minimal DSL extension registry for the multi-agent workflow.

Stage 2 does not rewrite the compiler. Instead, it accepts a narrow class of
safe DSL extensions and lowers them into the current DSL before compilation.
This keeps the existing compiler/evaluator pipeline intact while still allowing
small, explicit language growth.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

_EXT_FILE_ENV = "AUTORESEARCH_DSL_EXTENSIONS_FILE"
_DEFAULT_FILE = "dsl_extensions_registry.json"
_SUPPORTED_KINDS = {"primitive_macro"}
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def registry_path(base_dir: str | Path | None = None) -> Path:
    env_path = os.environ.get(_EXT_FILE_ENV)
    if env_path:
        return Path(env_path).expanduser().resolve()

    if base_dir is None:
        base_dir = Path(__file__).resolve().parent
    return Path(base_dir).resolve() / _DEFAULT_FILE


def load_extensions(base_dir: str | Path | None = None) -> list[dict[str, Any]]:
    path = registry_path(base_dir)
    if not path.exists():
        return []

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []

    extensions = payload.get("extensions", [])
    if not isinstance(extensions, list):
        return []
    return [ext for ext in extensions if isinstance(ext, dict)]


def extension_version(base_dir: str | Path | None = None) -> str:
    payload = {
        "extensions": load_extensions(base_dir),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def supported_extension_kinds() -> list[str]:
    return sorted(_SUPPORTED_KINDS)


def default_extension_catalog() -> list[dict[str, Any]]:
    """Small built-in catalog for stage-2 proposals."""
    return [
        {
            "name": "mix",
            "kind": "primitive_macro",
            "parameters": ["a", "b", "alpha"],
            "expansion_template": "({alpha}) * ({a}) + (1 - ({alpha})) * ({b})",
            "description": "Blend two update branches with a scalar coefficient.",
            "source": "builtin_catalog",
        },
        {
            "name": "gated",
            "kind": "primitive_macro",
            "parameters": ["value", "gate"],
            "expansion_template": "sigmoid({gate}) * ({value})",
            "description": "Gate an update branch with a sigmoid activation.",
            "source": "builtin_catalog",
        },
        {
            "name": "stable_mix",
            "kind": "primitive_macro",
            "parameters": ["a", "b", "gate"],
            "expansion_template": "sigmoid({gate}) * ({a}) + (1 - sigmoid({gate})) * ({b})",
            "description": "Blend two branches using a learned gate.",
            "source": "builtin_catalog",
        },
    ]


def _safe_text(value: Any) -> str:
    return str(value or "").strip()


def validate_extension_proposal(proposal: dict[str, Any], base_dir: str | Path | None = None) -> tuple[bool, str]:
    kind = _safe_text(proposal.get("kind"))
    name = _safe_text(proposal.get("name"))
    params = proposal.get("parameters") or []
    template = _safe_text(proposal.get("expansion_template"))

    if kind not in _SUPPORTED_KINDS:
        return False, f"unsupported extension kind: {kind or '<missing>'}"
    if not _NAME_RE.match(name):
        return False, f"invalid extension name: {name or '<missing>'}"
    if not isinstance(params, list) or not params:
        return False, "primitive_macro requires a non-empty parameters list"
    if len(params) != len(set(params)):
        return False, "primitive_macro parameters must be unique"
    for param in params:
        if not _NAME_RE.match(_safe_text(param)):
            return False, f"invalid parameter name: {param}"
    if not template:
        return False, "primitive_macro requires expansion_template"

    existing_names = {ext.get("name") for ext in load_extensions(base_dir)}
    if name in existing_names:
        return False, f"extension already registered: {name}"

    return True, "ok"


def accept_extension_proposal(
    proposal: dict[str, Any],
    base_dir: str | Path | None = None,
    metadata: dict[str, Any] | None = None,
) -> tuple[bool, dict[str, Any] | None, str]:
    ok, reason = validate_extension_proposal(proposal, base_dir)
    if not ok:
        return False, None, reason

    record = {
        "name": _safe_text(proposal.get("name")),
        "kind": _safe_text(proposal.get("kind")),
        "parameters": [str(p).strip() for p in proposal.get("parameters", [])],
        "expansion_template": _safe_text(proposal.get("expansion_template")),
        "description": _safe_text(proposal.get("description")),
        "accepted_by": _safe_text(proposal.get("accepted_by")) or "reviewer",
        "rationale": _safe_text(proposal.get("rationale")),
        "metadata": metadata or {},
    }

    path = registry_path(base_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"extensions": load_extensions(base_dir)}
    payload["extensions"].append(record)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return True, record, "accepted"


def _split_top_level_args(arg_text: str) -> list[str]:
    args: list[str] = []
    depth = 0
    current: list[str] = []
    for ch in arg_text:
        if ch == "," and depth == 0:
            args.append("".join(current).strip())
            current = []
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        current.append(ch)
    tail = "".join(current).strip()
    if tail:
        args.append(tail)
    return args


def _replace_macro_calls(text: str, ext: dict[str, Any]) -> tuple[str, int, str | None]:
    name = str(ext.get("name", ""))
    params = list(ext.get("parameters", []))
    template = str(ext.get("expansion_template", ""))
    if not name or not params or not template:
        return text, 0, f"invalid extension record for {name or '<unknown>'}"

    replaced = 0
    idx = 0
    out: list[str] = []
    while idx < len(text):
        match = re.search(rf"\b{re.escape(name)}\s*\(", text[idx:])
        if not match:
            out.append(text[idx:])
            break

        start = idx + match.start()
        paren = idx + match.end() - 1
        out.append(text[idx:start])

        depth = 0
        end = None
        for pos in range(paren, len(text)):
            ch = text[pos]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    end = pos
                    break

        if end is None:
            return text, replaced, f"unmatched parentheses while expanding {name}"

        raw_args = text[paren + 1 : end]
        args = _split_top_level_args(raw_args)
        if len(args) != len(params):
            return text, replaced, (
                f"extension {name} expected {len(params)} args, got {len(args)}"
            )

        mapping = {param: arg for param, arg in zip(params, args)}
        out.append(template.format_map(mapping))
        replaced += 1
        idx = end + 1

    return "".join(out), replaced, None


def apply_extensions(
    dsl_text: str,
    base_dir: str | Path | None = None,
) -> tuple[str, dict[str, Any], str | None]:
    """Apply accepted DSL extensions as macro rewrites."""
    current = dsl_text
    applied: list[dict[str, Any]] = []

    for ext in load_extensions(base_dir):
        if ext.get("kind") != "primitive_macro":
            continue
        current, count, error = _replace_macro_calls(current, ext)
        if error:
            return dsl_text, {"applied_extensions": applied}, error
        if count:
            applied.append({"name": ext.get("name"), "kind": ext.get("kind"), "count": count})

    return current, {"applied_extensions": applied}, None
