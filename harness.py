# Copyright 2026 Dream02 Squad (Apache-2.0)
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

"""PE-Gate Harness v2.8: Contract-Planned, Pre-Flight Audited, Fresh-Context Verified.

Four-stage, model-agnostic engineering harness built for Physical-Engineering's
Last Exam (PLE) over `taskbridge`:

1. Contract Planner (read-only + least-privilege read-only MCP + turn cap):
   Briefly inspects workspace layout and primary inputs without solving, and
   extracts an Engineering Contract listing real deliverable paths, formats,
   governing hard constraints (G=1 safety/code gates), calculation methods,
   and independent verification checks.
2. Originator / Worker (full tools + Hybrid Direct/Catalog MCP + Anti-Premature-Exit Gate):
   Executes calculations via code, checkpoints a valid minimum-viable
   deliverable package before deep optimization, validates `.py`/`.json`
   syntax & executable-statement presence in-memory immediately on
   `write_file`/`edit_file` (with numbered context lines on error), guards
   against binary `write_file`/`edit_file` corruption, protocol NUL-byte
   errors, no-op `edit_file` thrashing, single-line `read_file` crawls,
   inline `python3 -c` one-liner thrashing, workdir-relative path doubling
   (`work/...` inside `/work`), and consecutive/alternating/same-binary
   failing tool loops (`[HARNESS LOOP BREAKER]` with duplicate-call circuit
   breaker + missing-binary/offline-module hints), and enforces a deterministic
   Deliverable-Presence & Unfinished-Intent Gate so the agent cannot silently
   abandon a task with zero deliverables.
3. Deterministic Zero-Write Pre-Flight Container Audit (0 model tokens):
   Runs a shell-safe zlib+base64 zero-disk-write container audit over
   contracted + instruction-specified deliverables: existence, non-zero bytes,
   ZIP/DOCX/XLSX integrity & zero-byte members, Excel formula-error (#REF!,
   #DIV/0!, #VALUE!, #NAME?, #N/A, #NUM!, #NULL!, #SPILL!, #CALC!) and
   uncached-formula scans both standalone and inside ZIPs, DOCX
   body+header+footer XML run-joined placeholder scans, nested ZIP
   JSON/CSV/PY/PDF/IFC/DXF checks, in-memory Python AST syntax & executable
   statement-count checks (catching comment-only stubs and single-line `echo`
   literal `\\n` scripts with zero `__pycache__` pollution), plus structural
   JSON Pre-Flight VETO of erroneous Checker `PASS` verdicts whenever hard
   structural defects remain.
4. Independent Fresh-Context PE Checker + Bounded Fix Loop (read-only):
   Starts a clean conversation with zero Worker trace to prevent shared-context
   confirmation bias, independently recomputes governing constraints and checks
   all deliverables (capped at `CHECKER_MAX_TURNS`), and either replies `PASS`
   or returns numbered `[CRITICAL]` / `[MAJOR]` defects for targeted
   remediation (up to `MAX_FIX_ROUNDS`, with protected Round-2 verification
   budget on long tasks).

Cross-model portability: native OpenAI tool calling by default, with automatic
HTTP 400 fallback to tolerant `<tool_call>` + escape-free `<write_file>`
prompt-based tool execution (handling Python literals `True`/`False`/`None` and
`\'` escapes via safe AST fallback) for open-weight models/endpoints that do
not expose native function calling (e.g., Ollama `gemma3:4b`, `qwen2.5vl:7b`).
Zero task-specific hard-coding.
"""

from __future__ import annotations

import ast
import asyncio
import base64
import dataclasses
import json
import os
import posixpath
import re
import shlex
import zlib
from typing import Any, Awaitable, Callable

import taskbridge

# Model reasoning effort defaults: `max` for Claude/GLM/GPT-6/DeepSeek-V4,
# `high` for Gemini/gpt-oss, omitted for local models when REASONING_EFFORT=none
# or MODEL_API starts with openai-compatible/.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
WRAP_UP_SEC = int(os.environ.get("PE_GATE_WRAP_UP_SEC", "240"))
RESULT_CHARS = int(os.environ.get("PE_GATE_RESULT_CHARS", "24000"))
RETRY_WAITS = (5, 15, 30, 60, 120)
CUT_KEEP = 1000
MAX_NUDGES = 3
MAX_GATE_NUDGES = int(os.environ.get("PE_GATE_MAX_GATE_NUDGES", "3"))
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
MIN_OUTPUT_TOKENS = 1024

PLAN_SHARE = float(os.environ.get("PE_GATE_PLAN_SHARE", "0.10"))
CHECK_SHARE = float(os.environ.get("PE_GATE_CHECK_SHARE", "0.28"))
MIN_STEP_SEC = int(os.environ.get("PE_GATE_MIN_STEP_SEC", "120"))
MAX_FIX_ROUNDS = int(os.environ.get("PE_GATE_MAX_FIX_ROUNDS", "2"))
PLANNER_MAX_TURNS = int(os.environ.get("PE_GATE_PLANNER_MAX_TURNS", "12"))
CHECKER_MAX_TURNS = int(os.environ.get("PE_GATE_CHECKER_MAX_TURNS", "24"))

# Hybrid MCP exposure thresholds (mirrors PLE protocol's ~500 KB catalog note
# and OpenAI's 128-function limit).
DIRECT_MCP_CHARS = int(os.environ.get("PE_GATE_DIRECT_MCP_CHARS", "40000"))
MAX_DIRECT_TOOLS = int(os.environ.get("PE_GATE_MAX_DIRECT_TOOLS", "128"))

CONTEXT_FULL = re.compile(
    r"context.?(length|window|size|limit)|maximum context|too many tokens"
    r"|prompt is too long|maximum prompt length"
    r"|(?:input|prompt|request|messages?)\b[^.]{0,40}(?:too long|exceed)"
    r"|exceed[^.]{0,40}(?:token|context)",
    re.I,
)

UNSUPPORTED_PARAM = re.compile(
    r"unsupported|unrecogni[sz]ed|unknown|not supported|does not support"
    r"|not (?:allowed|permitted)|extra (?:inputs|fields)|unexpected",
    re.I,
)

NO_TOOLS_RE = re.compile(
    r"does not support tools|tool[ _-]?(?:use|call|calling)s?\b[^.]{0,40}"
    r"(?:not supported|unsupported)|tools?\b[^.]{0,40}(?:not supported|unsupported)",
    re.I,
)

PROMPT_TOOL_CALL_RE = re.compile(
    r"(?:```tool_call\s*(.*?)\s*```|<tool_call>\s*(.*?)\s*</tool_call>)",
    re.S | re.I,
)
PROMPT_WRITE_FILE_RE = re.compile(
    r"<write_file\s+path=[\"']([^\"'\r\n]+)[\"'](?:\s+append=[\"']?(true|false)[\"']?)?\s*>"
    r"\r?\n?(.*?)</write_file>",
    re.S | re.I,
)
PROMPT_BASH_RE = re.compile(
    r"<bash(?:\s+command=[\"'](.*?)[\"'])?\s*>(.*?)</bash>",
    re.S | re.I,
)
_STRIP_FENCE_EXTS = frozenset({
    ".py",
    ".json",
    ".csv",
    ".yaml",
    ".yml",
    ".sh",
    ".sql",
    ".toml",
    ".xml",
})

# Binary container/document formats that must be generated via bash/Python
# rather than plain-text `write_file` (prevents corrupting .zip/.xlsx/.docx).
BINARY_WRITE_EXTS = frozenset({
    ".zip",
    ".xlsx",
    ".xlsm",
    ".docx",
    ".pptx",
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".tar",
    ".gz",
    ".7z",
})

# Heuristic patterns indicating a short reply that stopped mid-investigation
# rather than concluding a finished task (e.g. "Let me check API access.").
UNFINISHED_INTENT_RE = re.compile(
    r"(?:^|\.\s+|\n)(?:"
    r"let me (?:check|inspect|read|look|verify|run|search|examine|query|open|find|try|test)"
    r"|now (?:let(?:'s| me)|i(?:'ll| will) (?:check|inspect|read|look|verify|run|query))"
    r"|next[, ]+(?:i(?:'ll| will)|let(?:'s| me)) "
    r"|i(?:'ll| will) now (?:check|inspect|read|look|verify|run|query|investigate)"
    r")",
    re.I,
)

READ_ONLY_MCP_HINTS = (
    "get",
    "list",
    "read",
    "search",
    "query",
    "find",
    "show",
    "describe",
    "fetch",
    "view",
    "inspect",
    "count",
    "info",
    "status",
    "export",
)

WRITE_MCP_WORDS = (
    "create",
    "write",
    "update",
    "delete",
    "remove",
    "post",
    "put",
    "patch",
    "send",
    "set",
    "add",
    "close",
    "edit",
    "submit",
    "approve",
    "assign",
    "upload",
)

WRAP_UP_MSG = {
    "role": "user",
    "content": (
        "Time is up for this step. Stop calling tools and reply concisely with"
        " your current findings, exact deliverable paths written so far, and"
        " key numerical results."
    ),
}

PLANNER_SYSTEM = """You are a senior licensed Professional Engineer (PE) scoping a task in an isolated Linux container with no internet access (bash starts in {workdir}).{mcp_note}
Scope ONLY: inspect workspace layout, primary input files, and read-only MCP services briefly, then promptly emit the Engineering Contract. DO NOT solve the task, run full engineering calculations, create, modify, or delete any file or remote record during planning.

Reply with a concise, actionable Engineering Contract using these exact headings:

## DELIVERABLES
List ONLY standalone required output files that must exist directly on disk, each on its own bullet line starting with its real container path copied verbatim from the task:
- /real/container/path.ext | format | required contents/schema
(Use ONLY real container paths from the task; do NOT invent placeholder prefixes or list internal archive members that only live inside a .zip unless also required standalone on disk. If the task also expects a substantive final message or database/MCP action, note that separately.)

## HARD_CONSTRAINTS
List every safety, feasibility, code, unit, schema, licensing, and archive-structure requirement whose violation would fail an engineering review (G=0 hard-constraint cliff).

## DATA_AND_METHOD
Summarize primary input files, governing standards/tables, unit conventions, and the deterministic computation sequence.

## INDEPENDENT_VERIFICATION_CHECKS
List the exact calculations, boundary checks, and file-integrity inspections an independent checker must recompute from primary documents."""

WORKER_SYSTEM = """You are an expert licensed Professional Engineer executing a task in an isolated Linux container with no internet access (bash starts in {workdir}).{mcp_note}
An Engineering Contract follows the task prompt; use it, and correct it wherever primary task documents disagree.

Operating discipline:
1. Compute with Python/code, never by hand. Explicitly verify unit conversions (SI vs Imperial) and sign conventions.
2. Milestone-first packaging: as soon as you have a feasible, hard-constraint-compliant solution, write and validate the complete deliverable files at their exact target paths BEFORE spending remaining budget on secondary cost/sensitivity optimization. Never leave target output paths empty or missing.
3. If an API/service returns an error (e.g., auth/permission), inspect local configs, environment variables, MCP tools, or alternative local files rather than stopping early.
4. Produce office/CAD/binary deliverables (docx, xlsx, pdf, dxf, ifc, zip) with Python libraries in the container and verify zero formula errors (#REF!, #DIV/0!, #VALUE!, #NAME?, #N/A) and zero unresolved placeholders.
5. Before replying without tool calls, confirm every required deliverable exists on disk, is non-empty, opens cleanly, and satisfies every hard constraint.
6. Finish by replying without tool calls: summarize each deliverable path, format, compliance with hard constraints, and key computed results."""

VERIFIER_SYSTEM = """You are an independent PE Checker performing a cold QA/QC review in a Linux container (bash starts in {workdir}).{mcp_note}
You have NOT seen the originator's working steps or scripts. You are given ONLY: the original task, the Engineering Contract, a deterministic Pre-Flight Container Audit, and the originator's summary.

Rules:
- DO NOT create, modify, or delete any file or remote state.
- Open every deliverable and the primary source documents with your read-only tools.
- Independently verify:
  1. Exact deliverable paths, non-empty sizes, archive/workbook/script integrity, and required filenames/columns/sheets.
  2. Every HARD CONSTRAINT (G=1 safety, feasibility, code clauses, clearances, limits, unit consistency, formula roll-ups, required dispositions). Recompute governing numbers with fresh Python commands from primary inputs rather than trusting the summary.
  3. Any discrepancies or warnings flagged in the Pre-Flight Audit (corrupt archives, Excel formula errors, placeholders, syntax errors, missing files).
- If every deliverable and hard constraint holds without material gaps, reply with the single word:
PASS
- Otherwise, reply with a concise numbered defect list tagging each item `[CRITICAL / G=0 RISK]` or `[MAJOR]`, citing the exact file, rule/equation, observed value, and required fix."""


def visible(text: str | None) -> str:
  """Strips inline `<think>...</think>` blocks emitted by local reasoning models."""
  return re.sub(r"<think>.*?(?:</think>|$)", "", text or "", flags=re.S).strip()


def resolve_path(path: str, workdir: str) -> str:
  """Resolves a container path relative to `workdir` using POSIX semantics."""
  p = (path or "").strip()
  if not p:
    return p
  if p.startswith("/"):
    return posixpath.normpath(p)
  base = workdir if workdir and workdir.startswith("/") else "/"
  return posixpath.normpath(posixpath.join(base, p))


def get_model() -> str:
  return os.environ.get("MODEL_NAME", "gemini-4-neon")


def get_effort(model: str | None = None) -> str | None:
  override = os.environ.get("REASONING_EFFORT")
  if override is not None:
    low = override.strip().lower()
    if low in ("", "none", "off", "null"):
      return None
    return low
  model_api = os.environ.get("MODEL_API", "").lower()
  if model_api.startswith("openai-compatible/"):
    return None
  m = (model or get_model()).lower()
  if any(tag in m for tag in MAX_EFFORT_MODELS):
    return "max"
  return "high"


def is_claude(model: str) -> bool:
  return "claude" in model.lower()


_CLIENT: Any = None


def get_client() -> Any:
  """Lazily initializes `openai.AsyncOpenAI` so tests can run offline."""
  global _CLIENT
  if _CLIENT is None:
    import openai  # pylint: disable=import-outside-toplevel

    _CLIENT = openai.AsyncOpenAI(max_retries=5, timeout=1800)
  return _CLIENT


def tool_def(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str] | None = None,
) -> dict[str, Any]:
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": properties,
              "required": list(properties) if required is None else required,
          },
      },
  }


CORE_TOOLS = [
    tool_def(
        "bash",
        (
            "Run a bash command in the task container and return exit code and"
            " output. Optional timeout_sec (default 120, max 600)."
        ),
        {
            "command": {"type": "string"},
            "timeout_sec": {"type": "integer"},
        },
        required=["command"],
    ),
    tool_def(
        "read_file",
        (
            "Read a UTF-8 text file in the task container. Optional 1-based"
            " start_line and end_line slice large files."
        ),
        {
            "path": {"type": "string"},
            "start_line": {"type": "integer"},
            "end_line": {"type": "integer"},
        },
        required=["path"],
    ),
    tool_def(
        "write_file",
        (
            "Create or overwrite a file in the task container (creates parents)."
            " Set append=true to write large files in parts."
        ),
        {
            "path": {"type": "string"},
            "content": {"type": "string"},
            "append": {"type": "boolean"},
        },
        required=["path", "content"],
    ),
    tool_def(
        "edit_file",
        (
            "Replace an exact substring `old_text` with `new_text` in an"
            " existing text file. Set replace_all=true to replace all matches."
        ),
        {
            "path": {"type": "string"},
            "old_text": {"type": "string"},
            "new_text": {"type": "string"},
            "replace_all": {"type": "boolean"},
        },
        required=["path", "old_text", "new_text"],
    ),
]
CORE_READ_ONLY = CORE_TOOLS[:2]

MCP_CATALOG_TOOLS = [
    tool_def(
        "mcp_find",
        (
            "Search the task's MCP tool catalog by name or keywords and return"
            " matching tool descriptions and JSON parameter schemas."
        ),
        {"query": {"type": "string"}},
        required=["query"],
    ),
    tool_def(
        "mcp_call",
        "Call one of the task's MCP tools by its catalog name.",
        {
            "tool": {"type": "string"},
            "arguments": {"type": "object"},
        },
        required=["tool", "arguments"],
    ),
]


@dataclasses.dataclass
class MCPBinding:
  """Mapping from an exposed OpenAI/catalog tool name to an MCP server tool."""

  exposed_name: str
  server_name: str
  tool_name: str
  client: taskbridge.MCPClient
  description: str
  input_schema: dict[str, Any]
  schema: dict[str, Any]
  read_only: bool


@dataclasses.dataclass
class MCPRegistry:
  """Hybrid direct/catalog MCP registry with role-aware least-privilege filtering."""

  bindings: dict[str, MCPBinding]
  direct_mode: bool

  def tools_for(self, *, read_only: bool) -> tuple[list[dict[str, Any]], str]:
    """Returns `(openai_tool_defs, system_prompt_note)` for the requested role."""
    base = list(CORE_READ_ONLY if read_only else CORE_TOOLS)
    subset = {
        k: v
        for k, v in self.bindings.items()
        if (v.read_only if read_only else True)
    }
    if not subset:
      return base, ""
    if self.direct_mode:
      return (
          base + [b.schema for b in subset.values()],
          "\nThe task also exposes MCP tools prefixed `mcp__<server>__<tool>`.",
      )
    by_server: dict[str, list[str]] = {}
    for name, binding in subset.items():
      by_server.setdefault(binding.server_name, []).append(name)
    catalog_lines = "\n".join(
        f"- {srv}: {', '.join(names)}" for srv, names in by_server.items()
    )
    role_scope = "read-only " if read_only else ""
    note = (
        f"\nThe task also offers {role_scope}MCP tools via `mcp_find` and"
        f" `mcp_call`. Available tools by server:\n{catalog_lines}"
    )
    return base + list(MCP_CATALOG_TOOLS), note

  def resolve(self, name: str) -> MCPBinding | None:
    """Resolves either an exposed catalog name or a unique raw MCP tool name."""
    if name in self.bindings:
      return self.bindings[name]
    matches = [b for b in self.bindings.values() if b.tool_name == name]
    if len(matches) == 1:
      return matches[0]
    return None

  def find(self, query: str, *, read_only: bool) -> str:
    """Finds MCP tools matching `query` within the caller's allowed scope."""
    allowed = {
        k: v
        for k, v in self.bindings.items()
        if (v.read_only if read_only else True)
    }
    words = [w for w in re.split(r"[^a-z0-9]+", (query or "").lower()) if w]

    def _score(item: tuple[str, MCPBinding]) -> int:
      name, b = item
      text = f"{name} {b.tool_name} {b.description}".lower()
      return (
          (query == name or query == b.tool_name) * 100
          + sum(w in name.lower() for w in words) * 3
          + sum(w in text for w in words)
      )

    best = [
        item
        for item in sorted(allowed.items(), key=_score, reverse=True)[:8]
        if _score(item) > 0
    ]
    if not best:
      return f"no allowed MCP tool matches {query!r}"
    entries = [
        f"{name}: {b.description[:400]}\nparameters:"
        f" {json.dumps(b.input_schema, ensure_ascii=False)}"
        for name, b in best
    ]
    while len(entries) > 1 and len("\n\n".join(entries)) > RESULT_CHARS:
      entries.pop()
    return "\n\n".join(entries)


def _slug(text: str, limit: int = 24) -> str:
  cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_") or "tool"
  return cleaned[:limit]


def _is_readonly_mcp(
    tool_name: str,
    description: str,
    annotations: dict[str, Any] | None = None,
) -> bool:
  if isinstance(annotations, dict):
    ro_hint = annotations.get("readOnlyHint")
    dest_hint = annotations.get("destructiveHint")
    if dest_hint is True:
      return False
    if ro_hint is True:
      return True
    if ro_hint is False:
      return False
  tlow = tool_name.lower()
  low = f"{tool_name} {description}".lower()
  tokens = set(re.split(r"[^a-z0-9]+", tlow))
  if any(w in tokens or tlow.startswith(w) for w in WRITE_MCP_WORDS):
    return False
  return any(
      tlow.startswith(p) or f"_{p}" in tlow or p in tokens
      for p in READ_ONLY_MCP_HINTS
  ) or "read-only" in low


def _normalize_mcp_schema(raw: dict[str, Any]) -> dict[str, Any]:
  if not isinstance(raw, dict):
    return {"type": "object", "properties": {}, "required": []}
  cleaned = {k: v for k, v in raw.items() if k != "$schema"}
  if cleaned.get("type") != "object":
    return {"type": "object", "properties": {}, "required": []}
  props = cleaned.get("properties")
  req = cleaned.get("required")
  out: dict[str, Any] = {
      **cleaned,
      "type": "object",
      "properties": props if isinstance(props, dict) else {},
  }
  if isinstance(req, list):
    out["required"] = [r for r in req if isinstance(r, str)]
  else:
    out["required"] = []
  return out


async def discover_mcp_tools(
    session: taskbridge.Session,
) -> MCPRegistry:
  """Connects to each task MCP server and builds a hybrid direct/catalog registry."""
  bindings: dict[str, MCPBinding] = {}
  used_names: set[str] = {
      t["function"]["name"] for t in CORE_TOOLS + MCP_CATALOG_TOOLS
  }
  for srv in session.mcp_servers:
    sname = str(srv.get("name") or "mcp")
    url = str(srv.get("url") or "")
    if not url:
      continue
    client = taskbridge.MCPClient(session, url, client="pe-gate-harness")
    try:
      await client.initialize()
      tools = await client.list_tools()
    except (taskbridge.TaskError, Exception) as exc:  # pylint: disable=broad-exception-caught
      await session.log(
          f"mcp[{sname}] discovery skipped: {type(exc).__name__}: {exc}"
      )
      continue
    for t in tools:
      tname = str(t.get("name") or "")
      if not tname:
        continue
      base = f"mcp__{_slug(sname, 18)}__{_slug(tname, 36)}"[:64]
      exposed = base
      idx = 2
      while exposed in used_names:
        suffix = f"_{idx}"
        exposed = base[: 64 - len(suffix)] + suffix
        idx += 1
      used_names.add(exposed)
      desc = (t.get("description") or f"MCP tool {tname} on {sname}").strip()
      input_schema = _normalize_mcp_schema(t.get("inputSchema") or {})
      openai_schema = {
          "type": "function",
          "function": {
              "name": exposed,
              "description": f"[MCP:{sname}] {desc}"[:500],
              "parameters": input_schema,
          },
      }
      bindings[exposed] = MCPBinding(
          exposed_name=exposed,
          server_name=sname,
          tool_name=tname,
          client=client,
          description=desc,
          input_schema=input_schema,
          schema=openai_schema,
          read_only=_is_readonly_mcp(tname, desc, t.get("annotations")),
      )

  schemas_json_len = (
      len(json.dumps([b.schema for b in bindings.values()])) if bindings else 0
  )
  direct_mode = (
      len(CORE_TOOLS) + len(bindings) <= MAX_DIRECT_TOOLS
      and schemas_json_len <= DIRECT_MCP_CHARS
  )
  if bindings:
    mode_str = "direct" if direct_mode else "catalog"
    await session.log(
        f"mcp: discovered {len(bindings)} tools"
        f" ({sum(1 for b in bindings.values() if b.read_only)} read-only,"
        f" mode={mode_str}, schema_bytes={schemas_json_len})"
    )
  return MCPRegistry(bindings=bindings, direct_mode=direct_mode)


def clip(text: str, limit: int = RESULT_CHARS) -> str:
  if len(text) <= limit:
    return text
  half = limit // 2
  return (
      f"{text[:half]}\n[... {len(text) - limit} characters cut ...]\n"
      f"{text[-half:]}"
  )


def marked(messages: list[dict[str, Any]], model: str) -> list[dict[str, Any]]:
  """Applies Claude ephemeral cache_control breakpoints without mutating input."""
  if not is_claude(model) or not messages:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


def extract_deliverable_paths(
    plan_text: str,
    instruction_text: str,
    workdir: str = "/",
) -> list[str]:
  """Extracts unique normalized container paths from the Planner's DELIVERABLES contract.

  Handles both absolute (`/app/out.zip`) and workdir-relative (`hello.txt`,
  `output/submission.zip`) deliverable paths, resolving relative paths against
  `workdir`. Strictly generic (zero task names).
  """
  found: list[str] = []
  seen: set[str] = set()

  def _add(raw_path: str) -> None:
    p = raw_path.strip("`\"'()[]<>,;:*")
    if not p or len(p) < 3 or " " in p:
      return
    if p.endswith("/") or "*" in p or "{" in p or "}" in p:
      return
    if p.startswith((
        "http://",
        "https://",
        "/exact/",
        "/real/",
        "/path/to/",
        "/your/",
    )):
      return
    leaf = p.rsplit("/", 1)[-1]
    if "." not in leaf or leaf.startswith(".") or leaf.endswith("."):
      return
    ext = leaf.rsplit(".", 1)[-1]
    if not ext.isalnum() or len(ext) > 8:
      return
    norm = resolve_path(p, workdir)
    if norm not in seen:
      seen.add(norm)
      found.append(norm)

  # 1) Parse the ## DELIVERABLES section of the planner's contract
  m = re.search(
      r"##\s*DELIVERABLES\b(.*?)(?=\n##\s+[A-Z_]|\Z)",
      visible(plan_text),
      re.S | re.I,
  )
  if m:
    block = m.group(1)
    for line in block.splitlines():
      stripped = line.strip()
      if not stripped:
        continue
      # Only scan the path column (before the first `|`) so input files cited
      # in the description column never pollute deliverable_paths.
      col0 = stripped.split("|", 1)[0].strip()
      lead = re.match(
          r"^(?:[-*]|\d+\.)\s+(?:\*\*|__)?`?([A-Za-z0-9._/\-]+\.[A-Za-z0-9]{1,8})`?(?:\*\*|__)?",
          col0,
      )
      if lead:
        _add(lead.group(1))
      for match in re.findall(r"(?<![A-Za-z0-9._\-])(/[A-Za-z0-9._/\-]+)", col0):
        _add(match)

  # 2) Always union explicit output/submission/deliverable file paths from the raw
  # instruction so Planner omissions (e.g., listing ZIP members instead of the
  # outer .zip) never bypass the Pre-Exit Gate or Pre-Flight Audit.
  if instruction_text:
    for match in re.findall(
        r"(/[A-Za-z0-9._/\-]*(?:output|submission|deliverable)[A-Za-z0-9._/\-]*\.[A-Za-z0-9]{1,8})",
        instruction_text,
        re.I,
    ):
      if "/inputs/" not in match.lower() and "/input/" not in match.lower():
        _add(match)
  if not found and instruction_text:
    for match in re.findall(
        r"(?:file named|named|into|to)\s+`([A-Za-z0-9._/\-]+\.[A-Za-z0-9]{1,8})`",
        instruction_text,
        re.I,
    ):
      _add(match)

  return found[:12]


def looks_unfinished(text: str) -> bool:
  """Detects empty or short mid-investigation replies that stopped prematurely."""
  cleaned = visible(text)
  if not cleaned:
    return True
  if len(cleaned) <= 600 and UNFINISHED_INTENT_RE.search(cleaned):
    return True
  return False


def _format_mcp_result(res: dict[str, Any]) -> str:
  content = res.get("content")
  parts: list[str] = []
  if isinstance(content, list):
    for item in content:
      if not isinstance(item, dict):
        parts.append(str(item))
        continue
      kind = item.get("type")
      if kind == "text" or isinstance(item.get("text"), str):
        parts.append(str(item.get("text", "")))
      elif kind == "resource":
        parts.append(json.dumps(item.get("resource"), ensure_ascii=False)[:RESULT_CHARS])
      elif kind == "resource_link":
        parts.append(json.dumps(item, ensure_ascii=False)[:RESULT_CHARS])
      else:
        parts.append(json.dumps(item, ensure_ascii=False))
  if not parts and res.get("structuredContent") is not None:
    parts.append(json.dumps(res["structuredContent"], ensure_ascii=False))
  text = "\n".join(parts) or "(no content)"
  if res.get("isError"):
    return f"mcp error: {text}"
  return text


def _count_py_statements(tree: ast.AST) -> int:
  """Counts non-docstring top-level executable statements in a Python AST."""
  body = getattr(tree, "body", [])
  return sum(
      1
      for node in body
      if not (
          isinstance(node, ast.Expr)
          and isinstance(getattr(node, "value", None), ast.Constant)
          and isinstance(node.value.value, str)
      )
  )


def _validate_written_text(target: str, text: str) -> str:
  """In-memory syntax & statement validation for written/edited `.py` and `.json` files."""
  ext = posixpath.splitext(target)[1].lower()
  if ext == ".py":
    try:
      tree = ast.parse(text, filename=target)
    except SyntaxError as exc:
      lines = text.splitlines()
      ln = exc.lineno or 1
      lo = max(1, ln - 3)
      hi = min(len(lines), ln + 3)
      ctx = "\n".join(
          f"{'>' if i == ln else ' '} {i:4d}: {lines[i - 1]}"
          for i in range(lo, hi + 1)
      )
      return (
          f"\n[HARNESS SYNTAX ERROR] {target} failed Python compile"
          f" ({type(exc).__name__}: {exc.msg} at line {ln}):\n{ctx}\n"
          "Fix the indentation/syntax error immediately before continuing."
      )
    if text.strip() and _count_py_statements(tree) == 0:
      hint = (
          " (detected literal `\\n` on a single comment line — write real"
          " multi-line newlines)"
          if len(text.splitlines()) <= 1 and "\\n" in text
          else ""
      )
      return (
          f"\n[HARNESS SYNTAX ERROR] {target} contains 0 executable Python"
          f" statements (comment/docstring-only stub){hint}. Write real"
          " executable Python code before continuing."
      )
  elif ext == ".json":
    try:
      json.loads(text)
    except ValueError as exc:
      return (
          f"\n[HARNESS SYNTAX ERROR] {target} is not valid JSON ({exc})."
          " Fix the JSON syntax immediately before continuing."
      )
  return ""


async def run_tool(
    session: taskbridge.Session,
    fn: dict[str, Any],
    mcp_registry: MCPRegistry,
    *,
    read_only: bool = False,
    until: float = 0.0,
) -> str:
  """Executes one tool call against the container or an MCP server."""
  name = str(fn.get("name") or "").split("<|")[0].strip()
  fn["name"] = name
  if name == "invalid_json":
    fn["arguments"] = "{}"
    return (
        "error: malformed JSON inside <tool_call>; emit ONLY raw valid JSON"
        " inside <tool_call>...</tool_call> with NO markdown code fences"
        " (use true/false/null, never True/False/None or \\'). For multi-line"
        " code/text files, use <write_file path=\"/path/to/file\">...raw"
        " content...</write_file> without JSON escaping."
    )
  try:
    args = json.loads(fn["arguments"] or "{}")
    if not isinstance(args, dict):
      raise TypeError("not a JSON object")
    fn["arguments"] = json.dumps(args, allow_nan=False)
  except (TypeError, ValueError) as exc:
    fn["arguments"] = "{}"
    return (
        f"error: the arguments are not a JSON object ({exc}); send the call"
        " again"
    )

  try:
    if name == "bash":
      cmd = args["command"]
      if not isinstance(cmd, str) or not cmd or "\x00" in cmd:
        return "error: bash command must be a non-empty string without NUL bytes"
      cap = int(session.limits.get("exec_timeout_sec") or 600)
      left = session.time_left()
      if left is not None:
        cap = min(cap, max(1, int(left - until)))
      req_timeout = args.get("timeout_sec", 120)
      timeout = (
          min(cap, max(1, int(req_timeout)))
          if isinstance(req_timeout, (int, float))
          and not isinstance(req_timeout, bool)
          else min(cap, 120)
      )
      result = await session.exec(cmd, timeout_sec=timeout)
      status = f"exit code {result['exit_code']}"
      if result.get("timed_out"):
        status += " (TIMED OUT)"
      return clip(f"{status}\n{result['output']}")

    if name == "read_file":
      raw_path = args["path"]
      if not isinstance(raw_path, str) or "\x00" in raw_path:
        return "error: path must be a valid string without NUL bytes"
      target = resolve_path(raw_path, session.workdir)
      raw_bytes = await session.read_file(target)
      if b"\x00" in raw_bytes[:8192]:
        return (
            f"{target} is a binary file ({len(raw_bytes)} bytes); inspect it"
            " with bash (python3, unzip -l, openpyxl, python-docx, ...)."
        )
      raw = raw_bytes.decode("utf-8", "replace")
      start = args.get("start_line")
      end = args.get("end_line")
      if isinstance(start, str) and start.strip().isdigit():
        start = int(start.strip())
      if isinstance(end, str) and end.strip().isdigit():
        end = int(end.strip())
      if isinstance(start, int) or isinstance(end, int):
        lines = raw.splitlines(keepends=True)
        lo = max(1, start) - 1 if isinstance(start, int) else 0
        hi = min(len(lines), end) if isinstance(end, int) else len(lines)
        sliced = "".join(lines[lo:hi])
        return clip(f"[lines {lo + 1}-{hi} of {len(lines)}]\n{sliced}")
      return clip(raw or "(empty file)")

    if name == "write_file":
      if read_only:
        return "error: write_file is not allowed in read-only role"
      raw_path = args["path"]
      if not isinstance(raw_path, str) or "\x00" in raw_path:
        return "error: path must be a valid string without NUL bytes"
      target = resolve_path(raw_path, session.workdir)
      ext = posixpath.splitext(target)[1].lower()
      if ext in BINARY_WRITE_EXTS:
        return (
            f"error: {target} is a binary archive/document format ({ext});"
            " do NOT use write_file on binary formats — generate it via bash"
            " with python3 (zipfile, openpyxl, python-docx, reportlab, etc.)."
        )
      append = bool(args.get("append", False))
      content_str = str(args["content"])
      size = await session.write_file(target, content_str, append=append)
      verb = "appended to" if append else "wrote"
      warn = "" if append else _validate_written_text(target, content_str)
      return f"{verb} {target} ({size} bytes total){warn}"

    if name == "edit_file":
      if read_only:
        return "error: edit_file is not allowed in read-only role"
      raw_path = args["path"]
      if not isinstance(raw_path, str) or "\x00" in raw_path:
        return "error: path must be a valid string without NUL bytes"
      target = resolve_path(raw_path, session.workdir)
      ext = posixpath.splitext(target)[1].lower()
      if ext in BINARY_WRITE_EXTS:
        return (
            f"error: {target} is a binary archive/document format ({ext});"
            " do NOT use edit_file on binary formats — regenerate it via bash"
            " with python3."
        )
      old_text = args["old_text"]
      new_text = args["new_text"]
      replace_all = bool(args.get("replace_all", False))
      if not old_text:
        return "error: old_text must be non-empty"
      if old_text == new_text:
        return (
            "error: old_text and new_text are identical (no-op edit rejected);"
            " inspect the actual failure and supply a genuinely different"
            " new_text."
        )
      raw_bytes = await session.read_file(target)
      if b"\x00" in raw_bytes[:8192]:
        return (
            f"error: {target} is a binary file ({len(raw_bytes)} bytes);"
            " do NOT use edit_file on binary files — modify it via bash/python3."
        )
      raw = raw_bytes.decode("utf-8", "replace")
      count = raw.count(old_text)
      if count == 0:
        return f"error: old_text not found in {target}"
      if count > 1 and not replace_all:
        return (
            f"error: old_text appears {count} times in {target}; provide more"
            " context or set replace_all=true"
        )
      updated = (
          raw.replace(old_text, new_text)
          if replace_all
          else raw.replace(old_text, new_text, 1)
      )
      size = await session.write_file(target, updated)
      warn = _validate_written_text(target, updated)
      return (
          f"edited {target} ({count if replace_all else 1} replacement(s),"
          f" {size} bytes){warn}"
      )

    if name == "mcp_find":
      return mcp_registry.find(str(args.get("query", "")), read_only=read_only)

    if name == "mcp_call":
      target_tool = str(args.get("tool", ""))
      tool_args = args.get("arguments") or {}
      if isinstance(tool_args, str):
        tool_args = json.loads(tool_args)
      if not isinstance(tool_args, dict):
        return "error: mcp_call arguments must be a JSON object"
      binding = mcp_registry.resolve(target_tool)
      if binding is None:
        return f"error: no MCP tool named {target_tool!r}; use mcp_find"
      if read_only and not binding.read_only:
        return (
            f"error: MCP tool {target_tool!r} is write-capable and blocked in"
            " read-only Planner/Checker role"
        )
      res = await binding.client.call_tool(binding.tool_name, tool_args)
      return clip(_format_mcp_result(res))

    if name in mcp_registry.bindings:
      binding = mcp_registry.bindings[name]
      if read_only and not binding.read_only:
        return (
            f"error: MCP tool {name!r} is write-capable and blocked in"
            " read-only Planner/Checker role"
        )
      res = await binding.client.call_tool(binding.tool_name, args)
      return clip(_format_mcp_result(res))

    return f"error: there is no tool named {name}"
  except (taskbridge.TaskError, KeyError, ValueError, TypeError) as exc:
    return f"error: {type(exc).__name__}: {exc}"


async def check_deliverables_exist(
    session: taskbridge.Session, paths: list[str]
) -> list[str]:
  """Returns the subset of contracted paths that are missing or 0-byte."""
  if not paths:
    return []
  quoted = " ".join(shlex.quote(p) for p in paths)
  cmd = (
      "for p in "
      + quoted
      + '; do if [ ! -s "$p" ]; then printf \'%s\\n\' "$p"; fi; done'
  )
  try:
    res = await session.exec(cmd, timeout_sec=30)
  except taskbridge.TaskError:
    return []
  return [
      line.strip()
      for line in (res.get("output") or "").splitlines()
      if line.strip()
  ]


# Pure in-memory, zero-disk-write Pre-Flight Audit script executed inside the
# task container. Never writes `__pycache__` or temp files next to deliverables.
PREFLIGHT_SCRIPT = r"""
import ast, csv, io, json, os, re, sys, zipfile

EXCEL_ERR_RE = re.compile(r"(?:^|[>\"'])(#REF!|#DIV/0!|#VALUE!|#NAME\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!)(?:$|[<\"'])")
PLACEHOLDER_RE = re.compile(r"\[(?:TBD|TODO|INSERT[^\]]*)\]|<<[^>]{2,40}>>", re.I)

def _py_stmt_count(tree):
    return sum(
        1 for n in tree.body
        if not (isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None), ast.Constant) and isinstance(n.value.value, str))
    )

def scan_xlsx_bytes(data):
    errs = []
    sheets = []
    uncached = 0
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        bad = zf.testzip()
        if bad is not None:
            return {"status": f"CORRUPT_XLSX:{bad}"}
        for name in zf.namelist():
            if name.startswith("xl/worksheets/") and name.endswith(".xml"):
                sheets.append(os.path.basename(name))
                txt = zf.read(name).decode("utf-8", "replace")
                found = sorted(set(EXCEL_ERR_RE.findall(txt)))
                if found:
                    errs.append(f"{os.path.basename(name)}:{','.join(found)}")
                for cm in re.finditer(r"<c\b[^>]*>(.*?)</c>", txt, re.S):
                    inner = cm.group(1)
                    if "<f" in inner and "<v>" not in inner and "<v " not in inner:
                        uncached += 1
    out = {"xlsx_sheets": len(sheets)}
    if errs:
        out["excel_formula_errors"] = errs[:10]
    if uncached:
        out["uncached_formula_cells"] = uncached
    return out

def _docx_xml_text(xml):
    paras = re.findall(r"<w:p\b[^>]*>(.*?)</w:p>", xml, re.S)
    if paras:
        return "\n".join(re.sub(r"<[^>]+>", "", p) for p in paras)
    return re.sub(r"<[^>]+>", " ", xml)

def scan_docx_bytes(data):
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        bad = zf.testzip()
        if bad is not None:
            return {"status": f"CORRUPT_DOCX:{bad}"}
        names = zf.namelist()
        if "word/document.xml" not in names:
            return {"status": "DOCX_MISSING_DOCUMENT_XML"}
        doc_xml = zf.read("word/document.xml").decode("utf-8", "replace")
        words = len(re.sub(r"<[^>]+>", " ", doc_xml).split())
        ph_set = set()
        for xn in names:
            if re.match(r"word/(?:document|header\d*|footer\d*)\.xml$", xn):
                part_xml = doc_xml if xn == "word/document.xml" else zf.read(xn).decode("utf-8", "replace")
                joined = _docx_xml_text(part_xml)
                ph_set.update(PLACEHOLDER_RE.findall(joined))
    out = {"docx_words": words}
    if words < 10:
        out["warning"] = "NEAR_EMPTY_DOCX"
    if ph_set:
        out["unresolved_placeholders"] = sorted(ph_set)[:8]
    return out

rows = []
for p in sys.argv[1:]:
    if not os.path.exists(p):
        rows.append({"path": p, "status": "MISSING"})
        continue
    sz = os.path.getsize(p)
    rec = {"path": p, "bytes": sz, "status": "OK" if sz > 0 else "EMPTY"}
    ext = os.path.splitext(p)[1].lower()
    try:
        if sz == 0:
            pass
        elif ext == ".zip":
            with zipfile.ZipFile(p) as zf:
                bad = zf.testzip()
                infos = zf.infolist()
                zeros = [i.filename for i in infos if not i.is_dir() and i.file_size == 0]
                rec["zip_members"] = len(infos)
                rec["members"] = [i.filename for i in infos[:30]]
                if bad is not None:
                    rec["status"] = f"CORRUPT_ZIP:{bad}"
                if zeros:
                    rec["zero_byte_members"] = zeros[:10]
                nested_warnings = []
                for info in infos[:100]:
                    if info.is_dir() or info.file_size == 0 or info.file_size > 20_000_000:
                        continue
                    mext = os.path.splitext(info.filename)[1].lower()
                    if mext == ".xlsx":
                        r = scan_xlsx_bytes(zf.read(info.filename))
                        if "excel_formula_errors" in r or "uncached_formula_cells" in r or r.get("status"):
                            nested_warnings.append({info.filename: r})
                    elif mext == ".docx":
                        r = scan_docx_bytes(zf.read(info.filename))
                        if "unresolved_placeholders" in r or r.get("warning") or r.get("status"):
                            nested_warnings.append({info.filename: r})
                    elif mext in (".md", ".txt"):
                        txt = zf.read(info.filename).decode("utf-8", "replace")
                        ph = sorted(set(PLACEHOLDER_RE.findall(txt)))[:5]
                        if ph:
                            nested_warnings.append({info.filename: {"unresolved_placeholders": ph}})
                    elif mext == ".json":
                        try:
                            json.loads(zf.read(info.filename).decode("utf-8"))
                        except Exception as je:
                            nested_warnings.append({info.filename: {"status": f"CHECK_FAIL:{type(je).__name__}:{str(je)[:80]}"}})
                    elif mext == ".py":
                        try:
                            psrc = zf.read(info.filename).decode("utf-8")
                            ptree = ast.parse(psrc, filename=info.filename)
                            if _py_stmt_count(ptree) == 0:
                                nested_warnings.append({info.filename: {"status": "EMPTY_PY_NO_STATEMENTS", "py_lines": len(psrc.splitlines())}})
                        except Exception as pe:
                            nested_warnings.append({info.filename: {"status": f"CHECK_FAIL:{type(pe).__name__}:{str(pe)[:80]}"}})
                    elif mext == ".pdf":
                        raw = zf.read(info.filename)
                        if not raw.startswith(b"%PDF-"):
                            nested_warnings.append({info.filename: {"status": "INVALID_PDF_HEADER"}})
                    elif mext == ".ifc":
                        txt = zf.read(info.filename).decode("utf-8", "replace")
                        if not ("ISO-10303-21;" in txt[:512] and "END-ISO-10303-21;" in txt[-512:]):
                            nested_warnings.append({info.filename: {"status": "IFC_FRAMING_ERROR"}})
                    elif mext == ".dxf":
                        txt = zf.read(info.filename).decode("utf-8", "replace")
                        if "EOF" not in txt[-128:]:
                            nested_warnings.append({info.filename: {"status": "DXF_MISSING_EOF"}})
                if nested_warnings:
                    rec["nested_warnings"] = nested_warnings[:10]
        elif ext == ".xlsx":
            with open(p, "rb") as f:
                rec.update(scan_xlsx_bytes(f.read()))
        elif ext == ".docx":
            with open(p, "rb") as f:
                rec.update(scan_docx_bytes(f.read()))
        elif ext == ".py":
            with open(p, encoding="utf-8") as f:
                src = f.read()
            tree = ast.parse(src, filename=p)
            stmts = _py_stmt_count(tree)
            lines_n = len(src.splitlines())
            rec["py_syntax"] = "OK"
            rec["py_lines"] = lines_n
            rec["py_stmts"] = stmts
            if stmts == 0:
                rec["status"] = "EMPTY_PY_NO_STATEMENTS"
                if lines_n <= 1 and "\\n" in src:
                    rec["py_literal_backslash_n"] = True
        elif ext == ".json":
            with open(p, encoding="utf-8") as f:
                json.load(f)
            rec["json"] = "OK"
        elif ext == ".csv":
            with open(p, encoding="utf-8", newline="") as f:
                r = list(csv.reader(f))
            rec["csv_rows"] = len(r)
            rec["csv_cols"] = len(r[0]) if r else 0
            if r:
                ragged = sum(1 for row in r[1:] if row and len(row) != len(r[0]))
                if ragged:
                    rec["csv_ragged_rows"] = ragged
        elif ext == ".ifc":
            with open(p, encoding="utf-8", errors="replace") as f:
                txt = f.read()
            rec["ifc_header_ok"] = "ISO-10303-21;" in txt[:512]
            rec["ifc_footer_ok"] = "END-ISO-10303-21;" in txt[-512:]
            rec["ifc_entities"] = len(re.findall(r"^#\d+\s*=", txt, re.M))
            if not (rec["ifc_header_ok"] and rec["ifc_footer_ok"]):
                rec["status"] = "IFC_FRAMING_ERROR"
        elif ext == ".pdf":
            with open(p, "rb") as f:
                raw = f.read()
            rec["pdf_header_ok"] = raw.startswith(b"%PDF-")
            rec["pdf_eof_ok"] = b"%%EOF" in raw[-1024:]
            if not rec["pdf_header_ok"]:
                rec["status"] = "INVALID_PDF_HEADER"
        elif ext == ".dxf":
            with open(p, encoding="utf-8", errors="replace") as f:
                txt = f.read()
            rec["dxf_eof_ok"] = "EOF" in txt[-128:]
            rec["dxf_sections"] = txt.count("\nSECTION\n") + (1 if txt.startswith("0\nSECTION\n") else 0)
            if not rec["dxf_eof_ok"]:
                rec["status"] = "DXF_MISSING_EOF"
        elif ext in (".md", ".txt"):
            with open(p, encoding="utf-8", errors="replace") as f:
                txt = f.read()
            rec["words"] = len(txt.split())
            ph = sorted(set(PLACEHOLDER_RE.findall(txt)))[:8]
            if ph:
                rec["unresolved_placeholders"] = ph
    except Exception as e:
        rec["status"] = f"CHECK_FAIL:{type(e).__name__}:{str(e)[:120]}"
    rows.append(rec)
print(json.dumps(rows, indent=2))
"""


PREFLIGHT_HARD_DEFECT_RE = re.compile(
    r'"status"\s*:\s*"(?:MISSING|EMPTY|EMPTY_PY_NO_STATEMENTS|CORRUPT_|CHECK_FAIL:'
    r'|IFC_FRAMING_ERROR|INVALID_PDF_HEADER|DOCX_MISSING_DOCUMENT_XML'
    r'|DXF_MISSING_EOF)'
    r'|"(?:excel_formula_errors|uncached_formula_cells|unresolved_placeholders'
    r'|zero_byte_members|nested_warnings)"',
)

_HARD_STATUS_PREFIXES = (
    "MISSING",
    "EMPTY",
    "CORRUPT_",
    "CHECK_FAIL:",
    "IFC_FRAMING_ERROR",
    "INVALID_PDF_HEADER",
    "DOCX_MISSING_DOCUMENT_XML",
    "DXF_MISSING_EOF",
)
_HARD_DEFECT_KEYS = (
    "excel_formula_errors",
    "uncached_formula_cells",
    "unresolved_placeholders",
    "zero_byte_members",
    "nested_warnings",
)


def parse_preflight_defects(audit_report: str) -> list[str]:
  """Structurally extracts hard structural defects from a Pre-Flight Audit report."""
  text = (audit_report or "").strip()
  if not text:
    return []
  start = text.find("[")
  end = text.rfind("]")
  if start != -1 and end > start:
    try:
      rows = json.loads(text[start : end + 1])
      if isinstance(rows, list):
        defects: list[str] = []
        for row in rows:
          if not isinstance(row, dict):
            continue
          path = str(row.get("path") or "<unknown>")
          status = str(row.get("status") or "")
          if any(status.startswith(pref) for pref in _HARD_STATUS_PREFIXES):
            sh = (
                " (Python file has 0 executable statements — likely a comment"
                " stub or `echo` with literal `\\n` turning the file into one"
                " comment line; rewrite a real multi-line script using"
                " `write_file`)"
                if status == "EMPTY_PY_NO_STATEMENTS"
                else ""
            )
            defects.append(f"{path}: status={status}{sh}")
          for key in _HARD_DEFECT_KEYS:
            val = row.get(key)
            if val:
              hint = (
                  " (recalculate workbook via LibreOffice headless so"
                  " data_only=True readers see cached values)"
                  if key == "uncached_formula_cells"
                  else ""
              )
              defects.append(f"{path}: {key}={val}{hint}")
        return defects
    except ValueError:
      pass
  if PREFLIGHT_HARD_DEFECT_RE.search(text):
    return ["Pre-Flight Audit output flagged hard structural defect(s)."]
  return []


def preflight_has_hard_defects(audit_report: str) -> bool:
  """Returns True when deterministic Pre-Flight Audit detected a hard structural defect."""
  return bool(parse_preflight_defects(audit_report))


_PREFLIGHT_ZB64 = base64.b64encode(
    zlib.compress(PREFLIGHT_SCRIPT.encode("utf-8"), level=9)
).decode("ascii")


def _preflight_runner() -> str:
  """Returns a compact, shell-safe ASCII one-liner executing PREFLIGHT_SCRIPT."""
  return (
      'import base64,zlib;exec(zlib.decompress('
      f'base64.b64decode("{_PREFLIGHT_ZB64}")).decode())'
  )


async def preflight_audit(
    session: taskbridge.Session, paths: list[str]
) -> str:
  """Runs a 0-token, zero-disk-write deterministic audit on contracted deliverables."""
  if not paths:
    return "Pre-Flight Audit: no explicit file paths extracted from contract."
  quoted = " ".join(shlex.quote(p) for p in paths)
  cmd = f"python3 -B -c {shlex.quote(_preflight_runner())} {quoted}"
  try:
    res = await session.exec(cmd, timeout_sec=60)
    out = (res.get("output") or "").strip()
    if res.get("exit_code") == 0 and out:
      return clip(f"Pre-Flight Container Audit:\n{out}", limit=8000)
    return (
        f"Pre-Flight Container Audit warning (exit {res.get('exit_code')}):"
        f" {out[:600]}"
    )
  except taskbridge.TaskError as exc:
    return f"Pre-Flight Container Audit skipped: {exc}"


@dataclasses.dataclass
class ModelCompatState:
  """Tracks adaptive OpenAI-compatible request parameters across a session."""

  token_limit_param: str = "max_completion_tokens"
  max_output_tokens: int = MAX_OUTPUT_TOKENS
  effort: str | None = None
  tools_mode: str = "native"

  def adapt_bad_request(self, error_text: str) -> bool:
    """Adapts request parameters when a provider returns HTTP 400."""
    if self.tools_mode == "native" and NO_TOOLS_RE.search(error_text):
      self.tools_mode = "prompt"
      return True
    if (
        self.token_limit_param == "max_completion_tokens"
        and "max_completion_tokens" in error_text
        and UNSUPPORTED_PARAM.search(error_text)
    ):
      self.token_limit_param = "max_tokens"
      return True
    if self.effort is not None and re.search(
        r"reasoning[._]effort|does not support thinking"
        r"|thinking\b[^.]{0,30}(?:not supported|unsupported)",
        error_text,
        re.I,
    ):
      self.effort = None
      return True
    if not UNSUPPORTED_PARAM.search(error_text) and re.search(
        r"max_?(?:completion_)?tokens|maxOutputTokens|output tokens",
        error_text,
        re.I,
    ):
      m_lim = re.search(r"(\d+)\s*\(exclusive\)", error_text)
      m_stated = re.search(
          r"at most (\d+)|(\d+), which is the maximum|maximum (?:allowed )?"
          r"(?:number of )?(?:output|completion) tokens (?:is |of )?(\d+)",
          error_text,
          re.I,
      )
      if m_lim:
        new_max = int(m_lim.group(1)) - 1
      elif m_stated:
        new_max = int(next(g for g in m_stated.groups() if g))
      else:
        new_max = self.max_output_tokens // 2
      if MIN_OUTPUT_TOKENS <= new_max < self.max_output_tokens:
        self.max_output_tokens = new_max
        return True
    return False


def build_prompt_tools_note(tools: list[dict[str, Any]]) -> str:
  """Formats tool schemas into a compact `<tool_call>` protocol for non-tool models."""
  has_write = any(
      (t.get("function") or {}).get("name") == "write_file" for t in tools
  )
  lines = [
      "\n\n## Tool-Calling Protocol (Prompt Mode)",
      "To invoke a tool, emit one or more blocks using this EXACT XML+JSON format:",
      "<tool_call>",
      '{"name": "read_file", "arguments": {"path": "/real/container/path"}}',
      "</tool_call>",
  ]
  if has_write:
    lines.extend([
        "To write multi-line text/code/JSON files WITHOUT JSON escaping, you may also emit:",
        '<write_file path="/real/container/path">',
        "...raw file content...",
        "</write_file>",
    ])
  lines.extend([
      "Rules:",
      "- Emit ONLY raw valid JSON inside `<tool_call>...</tool_call>` (use `true`/`false`/`null`, never `True`/`False`/`None` or `\\'`). Do NOT wrap `<tool_call>` inside markdown backtick code fences.",
      "- Use `<write_file path=\"...\">...</write_file>` (or `bash` with `python3`) for multi-line files; always use `bash` with `python3` for binary formats (.zip, .xlsx, .docx, .pdf).",
      "- After emitting tool calls, stop and wait for `<tool_response>` results.",
      "- When you have finished this step and need NO more tools, reply normally WITHOUT any `<tool_call>` or `<write_file>` tags.",
      "\nAvailable tools:",
  ])
  for t in tools:
    fn = t.get("function") or {}
    name = fn.get("name", "")
    desc = (fn.get("description") or "").strip()
    params = fn.get("parameters") or {}
    props = params.get("properties") or {}
    req = set(params.get("required") or [])
    arg_parts = [
        f"{k}{'*' if k in req else ''}:{v.get('type', 'any')}"
        for k, v in props.items()
    ]
    lines.append(f"- `{name}({', '.join(arg_parts)})`: {desc}")
  return "\n".join(lines)


def _sanitize_prompt_json(text: str) -> str:
  """Fixes common non-strict JSON quirks emitted by small open-weight models."""
  # 1. Invalid `\'` JSON escape inside double-quoted strings -> `'`
  fixed = re.sub(r"(?<!\\)\\'", "'", text)
  # 2. Unquoted Python literals as JSON values -> lowercase JSON literals
  fixed = re.sub(r"(:\s*)None\b", r"\1null", fixed)
  fixed = re.sub(r"(:\s*)True\b", r"\1true", fixed)
  fixed = re.sub(r"(:\s*)False\b", r"\1false", fixed)
  return fixed


def _parse_json_object(raw_block: str) -> Any:
  """Parses a JSON object from a prompt tool-call block with tolerant fallbacks."""
  try:
    return json.loads(raw_block, strict=False)
  except ValueError:
    pass
  start = raw_block.find("{")
  if start == -1:
    raise ValueError("no JSON object found")
  dec = json.JSONDecoder(strict=False)
  try:
    obj, _ = dec.raw_decode(raw_block, start)
    return obj
  except ValueError:
    pass
  sanitized = _sanitize_prompt_json(raw_block[start:])
  try:
    obj, _ = dec.raw_decode(sanitized, 0)
    return obj
  except ValueError:
    pass
  # Final safe fallback: pure AST literal evaluation (handles single quotes,
  # trailing commas, and Python None/True/False without executing any code).
  end = raw_block.rfind("}")
  if end > start:
    py_cand = raw_block[start : end + 1]
    py_cand = re.sub(r"(:\s*)null\b", r"\1None", py_cand)
    py_cand = re.sub(r"(:\s*)true\b", r"\1True", py_cand)
    py_cand = re.sub(r"(:\s*)false\b", r"\1False", py_cand)
    try:
      obj = ast.literal_eval(py_cand)
      if isinstance(obj, dict):
        return obj
    except (SyntaxError, ValueError):
      pass
  raise ValueError("malformed JSON object")


def parse_prompt_tool_calls(
    text: str,
) -> tuple[str, list[dict[str, Any]]]:
  """Extracts `<tool_call>` and `<write_file>` blocks in order and returns `(remaining_text, tool_calls)`."""
  ordered: list[tuple[int, dict[str, Any]]] = []
  src = text or ""

  for match in PROMPT_TOOL_CALL_RE.finditer(src):
    raw_block = (match.group(1) or match.group(2) or "").strip()
    for _ in range(3):
      raw_block = re.sub(
          r"^```[a-zA-Z0-9_-]*\s*|\s*```$", "", raw_block
      ).strip()
      raw_block = re.sub(
          r"^<tool_call>\s*|\s*</tool_call>$", "", raw_block, flags=re.I
      ).strip()
    bm = PROMPT_BASH_RE.fullmatch(raw_block)
    if bm:
      bcmd = (bm.group(1) or bm.group(2) or "").strip()
      if bcmd:
        ordered.append((
            match.start(),
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "arguments": json.dumps({"command": bcmd}, ensure_ascii=False),
                },
            },
        ))
        continue
    try:
      obj = _parse_json_object(raw_block)
    except ValueError:
      ordered.append((
          match.start(),
          {
              "type": "function",
              "function": {"name": "invalid_json", "arguments": raw_block},
          },
      ))
      continue
    if isinstance(obj, dict) and isinstance(obj.get("name"), str):
      raw_args = obj.get("arguments", {})
      arg_str = (
          raw_args
          if isinstance(raw_args, str)
          else json.dumps(raw_args, ensure_ascii=False)
      )
      ordered.append((
          match.start(),
          {
              "type": "function",
              "function": {"name": obj["name"], "arguments": arg_str},
          },
      ))
    else:
      ordered.append((
          match.start(),
          {
              "type": "function",
              "function": {"name": "invalid_tool_call", "arguments": raw_block},
          },
      ))

  for match in PROMPT_WRITE_FILE_RE.finditer(src):
    wpath = match.group(1).strip()
    wappend = (match.group(2) or "").lower() == "true"
    wcontent = match.group(3)
    if posixpath.splitext(wpath)[1].lower() in _STRIP_FENCE_EXTS:
      fm = re.match(
          r"^\s*```[a-zA-Z0-9_-]*\r?\n(.*?)\r?\n```\s*$", wcontent, re.S
      )
      if fm:
        wcontent = fm.group(1)
    ordered.append((
        match.start(),
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "arguments": json.dumps(
                    {"path": wpath, "content": wcontent, "append": wappend},
                    ensure_ascii=False,
                ),
            },
        },
    ))

  # Also accept standalone `<bash>` tags outside `<tool_call>` blocks
  no_tc_src = PROMPT_TOOL_CALL_RE.sub(lambda m: " " * len(m.group(0)), src)
  for match in PROMPT_BASH_RE.finditer(no_tc_src):
    bcmd = (match.group(1) or match.group(2) or "").strip()
    if bcmd:
      ordered.append((
          match.start(),
          {
              "type": "function",
              "function": {
                  "name": "bash",
                  "arguments": json.dumps({"command": bcmd}, ensure_ascii=False),
              },
          },
      ))

  ordered.sort(key=lambda item: item[0])
  calls = [
      {"id": f"ptc_{i}", **entry}
      for i, (_, entry) in enumerate(ordered, 1)
  ]
  cleaned = PROMPT_TOOL_CALL_RE.sub("", src)
  cleaned = PROMPT_WRITE_FILE_RE.sub("", cleaned)
  cleaned = PROMPT_BASH_RE.sub("", cleaned).strip()
  return cleaned, calls


def with_prompt_tools(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    wrap_up: bool = False,
) -> list[dict[str, Any]]:
  """Returns a shallow message list copy with prompt-mode tool instructions in system."""
  if not messages:
    return messages
  out = [dict(m) for m in messages]
  note = (
      "\n\nTime is up for this step: do NOT emit `<tool_call>` or `<write_file>` blocks."
      if wrap_up
      else build_prompt_tools_note(tools)
  )
  if out[0].get("role") == "system" and isinstance(out[0].get("content"), str):
    out[0]["content"] = out[0]["content"] + note
  else:
    out.insert(0, {"role": "system", "content": note.strip()})
  return out


async def shorten(
    session: taskbridge.Session, messages: list[dict[str, Any]]
) -> bool:
  """Truncates oldest half of long tool outputs while preserving thinking blocks."""
  long_idx = [
      n
      for n, m in enumerate(messages)
      if (
          m.get("role") == "tool"
          or (
              m.get("role") == "user"
              and str(m.get("content", "")).startswith("<tool_response ")
          )
      )
      and len(str(m.get("content", ""))) > 2 * CUT_KEEP
  ]
  if not long_idx:
    return False
  cut = long_idx[: max(1, len(long_idx) // 2)]
  for n in cut:
    messages[n]["content"] = (
        str(messages[n]["content"])[:CUT_KEEP]
        + "\n[... cut to save context; re-run the tool if needed]"
    )
  await session.log(f"context full: cut {len(cut)} old tool results")
  return True


async def recover(
    session: taskbridge.Session,
    messages: list[dict[str, Any]],
    exc: Exception,
    waits: Any,
    until: float,
    compat: ModelCompatState,
) -> bool:
  """Handles context overflow (400), parameter adaptation (400), and transient errors."""
  status = getattr(exc, "status_code", None)
  err_text = str(exc)
  if status == 400:
    if CONTEXT_FULL.search(err_text):
      return await shorten(session, messages)
    if compat.adapt_bad_request(err_text):
      await session.log(
          f"adapted 400 params: param={compat.token_limit_param}"
          f" max_out={compat.max_output_tokens} effort={compat.effort}"
          f" tools_mode={compat.tools_mode}"
      )
      return True
    return False
  wait = next(waits, None)
  if wait is None or not (
      status is None or status in (408, 409, 429) or status >= 500
  ):
    return False
  left = session.time_left()
  if left is not None and left > until:
    wait = min(wait, left - until)
  await session.log(
      f"model call failed ({err_text[:200]}); retrying in {wait:.0f} s"
  )
  await asyncio.sleep(max(0.0, wait))
  return True


def conversation(
    system: str,
    session: taskbridge.Session,
    prompt: str,
    *,
    mcp_note: str = "",
) -> list[dict[str, Any]]:
  return [
      {
          "role": "system",
          "content": system.format(workdir=session.workdir, mcp_note=mcp_note),
      },
      {"role": "user", "content": prompt},
  ]


ChatFn = Callable[..., Awaitable[Any]]


async def _default_chat(
    *,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    tool_choice: str,
    effort: str | None,
    max_completion_tokens: int,
    token_limit_param: str = "max_completion_tokens",
) -> Any:
  kwargs: dict[str, Any] = {
      "model": model,
      "messages": marked(messages, model),
      token_limit_param: max_completion_tokens,
  }
  if tools:
    kwargs["tools"] = tools
    kwargs["tool_choice"] = tool_choice
  if effort is not None:
    kwargs["reasoning_effort"] = effort
  return await get_client().chat.completions.create(**kwargs)


OFFLINE_NET_CMD_RE = re.compile(
    r"\b(?:curl|wget|apt(?:-get)?|pip3?\s+install|yum|apk|npm\s+install)\b",
    re.I,
)
CMD_NOT_FOUND_RE = re.compile(r"command not found|exit code 127\b", re.I)


def _bash_binary_head(args_json: str) -> str:
  """Extracts the primary executable name from a serialized bash tool argument."""
  try:
    cmd = str(json.loads(args_json).get("command") or "").strip()
  except (ValueError, AttributeError):
    cmd = ""
  if not cmd:
    return ""
  # Skip leading `cd ... &&` or env assignments to identify the real command
  parts = re.split(r"\s*(?:&&|\|\||;)\s*", cmd)
  for seg in parts:
    toks = seg.strip().split()
    if not toks:
      continue
    if toks[0] in ("cd", "export", "mkdir"):
      continue
    return posixpath.basename(toks[0].strip("'\""))
  return posixpath.basename(cmd.split()[0].strip("'\""))


INLINE_PY_CMD_RE = re.compile(r"\bpython3?\s+-c\b")
INLINE_PY_ERR_RE = re.compile(
    r"SyntaxError|IndentationError|unexpected EOF while looking for matching"
    r"|syntax error near unexpected token|unterminated string literal",
    re.I,
)


def _loop_breaker_hint(
    name: str,
    args_json: str,
    content: str,
    repeat_streak: int,
    *,
    read_only: bool = False,
    same_bin_fails: int = 0,
    inline_py_streak: int = 0,
    workdir: str = "",
) -> str:
  """Returns concise loop-breaking and missing-tool diagnostics."""
  tips: list[str] = []
  triggered_loop = repeat_streak >= 2 or same_bin_fails >= 3

  if repeat_streak >= 2:
    tips.append(
        f"You called `{name}` with identical arguments {repeat_streak} times"
        " recently. Do NOT repeat the same call; change strategy."
    )
  elif same_bin_fails >= 3:
    bhead = _bash_binary_head(args_json) or "bash"
    tips.append(
        f"`{bhead}` failed {same_bin_fails} times recently. Stop retrying"
        " variations of this failing command and switch approaches."
    )

  if name == "bash":
    try:
      raw_cmd = str(json.loads(args_json).get("command") or "")
    except (ValueError, AttributeError):
      raw_cmd = args_json
    if OFFLINE_NET_CMD_RE.search(raw_cmd):
      if triggered_loop or "exit code 0" not in content:
        tips.append(
            "This container has NO internet access (egress=none): apt/curl/"
            "wget/pip install will always fail. Use already-installed Python 3"
            " stdlib/packages (zipfile, tarfile, openpyxl, python-docx, etc.)"
            " instead."
        )
    if CMD_NOT_FOUND_RE.search(content):
      if re.search(r"/(?:usr|bin|opt|local)/[^\s\"']*python", raw_cmd):
        tips.append(
            "Hardcoded Python path not found in this container; invoke plain"
            " `python3` via PATH (or check `command -v python3`)."
        )
      else:
        tips.append(
            "Binary not installed in container (and egress=none); use Python 3"
            " stdlib or installed packages (e.g. `python3` with `zipfile`,"
            " `tarfile`, `json`, `csv`, `openpyxl`, `python-docx`) instead."
        )
    if "ModuleNotFoundError" in content or "ImportError" in content:
      tips.append(
          "Python module not installed in this offline container"
          " (egress=none); use Python 3 stdlib (`zipfile`, `xml.etree`, `csv`,"
          " `json`, `math`) or check available packages."
      )
    is_inline_py = bool(INLINE_PY_CMD_RE.search(raw_cmd))
    if is_inline_py and INLINE_PY_ERR_RE.search(content):
      if read_only:
        tips.append(
            "You are in a read-only role (`write_file` is unavailable): use a"
            " simpler read-only `read_file` / `bash` command or emit your"
            " concise contract/verdict now."
        )
      else:
        tips.append(
            "Multi-line Python loops/blocks fail in single-line `python3 -c`"
            " due to shell quoting/indentation; write a script file with"
            " `write_file` (e.g. `/tmp/run.py`) and execute `python3 /tmp/run.py`."
        )
    elif not read_only and is_inline_py and inline_py_streak >= 3:
      tips.append(
          f"You ran inline `python3 -c` {inline_py_streak} times recently."
          " Stop iterating on fragile one-liners; write a clean script with"
          " `write_file` (e.g. `/tmp/run.py`) and run `python3 /tmp/run.py` to"
          " generate the deliverable files on disk."
      )
    if workdir and workdir.startswith("/") and len(workdir.strip("/")) >= 2:
      wrel = workdir.strip("/").split("/")[0]
      if re.search(rf"(?:^|[\s'\"=><]){re.escape(wrel)}/", raw_cmd):
        tips.append(
            f"Your command used relative path `{wrel}/...` while bash already"
            f" runs inside `{workdir}` (resolving to `{workdir}/{wrel}/...`)."
            f" Use absolute `/{wrel}/...` or `./...` instead."
        )

  if read_only and triggered_loop:
    tips.append(
        "Read-only role reminder: do NOT attempt to solve or create files here"
        " — emit your concise contract or verification verdict now."
    )

  if not tips:
    return ""
  tag = "[HARNESS LOOP BREAKER]" if triggered_loop else "[HARNESS HINT]"
  return f"\n{tag} " + " ".join(tips)


async def run_agent(
    session: taskbridge.Session,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    until: float,
    mcp_registry: MCPRegistry,
    *,
    read_only: bool = False,
    final: bool = False,
    deliverable_paths: list[str] | None = None,
    wrap_up_cap: float = WRAP_UP_SEC,
    max_tool_turns: int | None = None,
    compat: ModelCompatState | None = None,
    chat_fn: ChatFn | None = None,
    model: str | None = None,
    effort: str | None = None,
    retry_waits: tuple[float, ...] = RETRY_WAITS,
) -> str:
  """Runs one tool-calling agent role with time-budgeting and premature-exit guard."""
  model_name = model or get_model()
  if compat is None:
    eff = get_effort(model_name) if effort is None else effort
    compat = ModelCompatState(effort=eff)
  call_model = chat_fn or _default_chat

  nudges, gate_nudges, head, tool_turns = 0, 0, "", 0
  waits = iter(retry_waits)
  recent_sigs: list[tuple[str, str]] = []
  recent_failed_bins: list[str] = []
  recent_inline_py: list[bool] = []
  tiny_read_path = ""
  tiny_read_streak = 0
  last_sig: tuple[str, str] | None = None
  last_failed = False
  last_err_snippet = ""
  consecutive_fail_streak = 0

  while True:
    left = session.time_left()
    hit_turn_cap = max_tool_turns is not None and tool_turns >= max_tool_turns
    wrap_up = hit_turn_cap or (left is not None and left < until)
    if wrap_up and messages[-1:] != [WRAP_UP_MSG]:
      messages.append(dict(WRAP_UP_MSG))

    if left is None:
      timeout = None
    elif wrap_up:
      timeout = max(1.0, min(wrap_up_cap, left))
    else:
      timeout = max(1.0, left - until)

    prompt_mode = compat.tools_mode == "prompt"
    req_messages = (
        with_prompt_tools(messages, tools, wrap_up=wrap_up)
        if prompt_mode
        else messages
    )
    call_kwargs: dict[str, Any] = {
        "model": model_name,
        "messages": req_messages,
        "tools": [] if prompt_mode else tools,
        "tool_choice": "none" if (wrap_up or prompt_mode) else "auto",
        "effort": compat.effort,
        "max_completion_tokens": compat.max_output_tokens,
    }
    if call_model is _default_chat:
      call_kwargs["token_limit_param"] = compat.token_limit_param

    try:
      reply = await asyncio.wait_for(call_model(**call_kwargs), timeout)
    except asyncio.TimeoutError:
      if wrap_up:
        return visible(head) or session.final_message
      continue
    except Exception as exc:  # pylint: disable=broad-exception-caught
      if await recover(session, messages, exc, waits, until, compat):
        continue
      raise

    waits = iter(retry_waits)
    if getattr(reply, "usage", None):
      u = reply.usage
      details = getattr(u, "prompt_tokens_details", None)
      await session.usage(
          model_name,
          getattr(u, "prompt_tokens", 0) or 0,
          getattr(u, "completion_tokens", 0) or 0,
          getattr(details, "cached_tokens", 0) or 0,
      )

    choices = getattr(reply, "choices", None) or []
    if not choices:
      if not wrap_up and nudges < MAX_NUDGES:
        nudges += 1
        await session.log(
            f"empty reply.choices from {model_name}; nudge #{nudges}"
        )
        messages.append({
            "role": "user",
            "content": "Continue and finish with your complete answer.",
        })
        continue
      return visible(head) or session.final_message

    choice = choices[0]
    message = choice.message
    cut = choice.finish_reason == "length"
    raw_text = head + (message.content or "")
    vis_text = visible(raw_text)

    # Preserve provider fields (e.g. Gemini thought_signature) verbatim.
    turn = (
        message.model_dump(exclude_none=True)
        if hasattr(message, "model_dump")
        else dict(message)
    )

    tool_calls = getattr(message, "tool_calls", None) or turn.get("tool_calls")
    prompt_calls: list[dict[str, Any]] = []
    if prompt_mode and not tool_calls:
      vis_text, prompt_calls = parse_prompt_tool_calls(vis_text)
      if not wrap_up and prompt_calls:
        tool_calls = prompt_calls

    if final and vis_text and (
        not looks_unfinished(vis_text) or not session.final_message
    ):
      session.final_message = vis_text

    if wrap_up or not tool_calls:
      turn.pop("tool_calls", None)
      if message.content:
        messages.append(turn)

      # Standard empty / cut-off reply nudge
      if not wrap_up and (cut or not vis_text) and nudges < MAX_NUDGES:
        nudges, head = nudges + 1, raw_text
        messages.append({
            "role": "user",
            "content": (
                "Your reply was cut off; continue from where it stopped."
                if cut
                else "Continue and finish with your complete answer."
            ),
        })
        continue

      # Anti-Premature-Exit & Deliverable-Presence Gate (Worker only)
      gate_margin = min(60.0, max(15.0, wrap_up_cap / 2.0))
      if (
          final
          and not wrap_up
          and gate_nudges < MAX_GATE_NUDGES
          and (left is None or left - until >= gate_margin)
      ):
        missing = await check_deliverables_exist(
            session, deliverable_paths or []
        )
        unfinished = looks_unfinished(vis_text)
        if missing or unfinished:
          gate_nudges += 1
          nudges, head = 0, ""
          reasons = []
          if unfinished:
            reasons.append(
                "Your reply stopped mid-investigation without completing the"
                " task."
            )
          if missing:
            reasons.append(
                "Required deliverable path(s) are missing or 0 bytes on disk: "
                + ", ".join(missing)
            )
          await session.log(
              f"pe-gate nudge #{gate_nudges}: {' | '.join(reasons)}"
          )
          messages.append({
              "role": "user",
              "content": (
                  "PRE-EXIT GATE BLOCKED TERMINATION:\n- "
                  + "\n- ".join(reasons)
                  + "\n\nDo NOT stop yet. Use your tools to resolve any"
                  " blockers, write and verify every required deliverable file"
                  " at its exact path, and then return your final summary."
              ),
          })
          continue

      return vis_text

    nudges, head = 0, ""
    tool_turns += 1

    def _call_sig(fn_obj: dict[str, Any]) -> tuple[str, str]:
      cname = str(fn_obj.get("name") or "").split("<|")[0].strip()
      raw_a = fn_obj.get("arguments") or "{}"
      try:
        parsed_a = json.loads(raw_a)
        if isinstance(parsed_a, dict):
          return (cname, json.dumps(parsed_a, sort_keys=True, allow_nan=False))
      except (TypeError, ValueError):
        pass
      return (cname, str(raw_a))

    def _is_failed_output(cname: str, out_text: str) -> bool:
      if out_text.startswith("error:"):
        return True
      if cname == "bash" and not out_text.startswith("exit code 0"):
        return True
      return False

    def _record_and_hint(fn_obj: dict[str, Any], out_text: str) -> str:
      nonlocal tiny_read_path, tiny_read_streak
      nonlocal last_sig, last_failed, last_err_snippet, consecutive_fail_streak
      sig = _call_sig(fn_obj)
      recent_sigs.append(sig)
      if len(recent_sigs) > 6:
        del recent_sigs[:-6]
      rep_count = sum(1 for s in recent_sigs if s == sig)
      failed = _is_failed_output(sig[0], out_text)
      if sig == last_sig and failed and last_failed:
        consecutive_fail_streak += 1
      elif failed:
        last_sig = sig
        last_failed = True
        consecutive_fail_streak = 1
      else:
        last_sig = sig
        last_failed = False
        consecutive_fail_streak = 0
      if failed:
        last_err_snippet = " | ".join(
            ln.strip() for ln in out_text.splitlines()[:2] if ln.strip()
        )[:220]
      else:
        last_err_snippet = ""

      is_inline_py = False
      if sig[0] == "bash":
        try:
          is_inline_py = bool(
              INLINE_PY_CMD_RE.search(str(json.loads(sig[1]).get("command") or ""))
          )
        except (ValueError, AttributeError):
          is_inline_py = False
      recent_inline_py.append(is_inline_py)
      if len(recent_inline_py) > 6:
        del recent_inline_py[:-6]
      inline_py_streak = sum(1 for x in recent_inline_py if x)

      bin_fails = 0
      extra_hint = ""
      if sig[0] == "read_file":
        try:
          rargs = json.loads(sig[1] or "{}")
          rpath = str(rargs.get("path") or "")
          s_ln = rargs.get("start_line")
          e_ln = rargs.get("end_line")
          if (
              isinstance(s_ln, int)
              and isinstance(e_ln, int)
              and (e_ln - s_ln) <= 2
              and rpath
          ):
            if rpath == tiny_read_path:
              tiny_read_streak += 1
            else:
              tiny_read_path, tiny_read_streak = rpath, 1
            if tiny_read_streak >= 3:
              extra_hint = (
                  f"\n[HARNESS HINT] You read `{rpath}` {tiny_read_streak} times"
                  " in tiny 1-3 line slices. Omit `start_line`/`end_line` (or"
                  " pass a wide range like 1-200) to inspect the file in one"
                  " call."
              )
          else:
            tiny_read_path, tiny_read_streak = "", 0
        except (ValueError, TypeError):
          tiny_read_path, tiny_read_streak = "", 0
      else:
        tiny_read_path, tiny_read_streak = "", 0
      if sig[0] == "bash" and not out_text.startswith("exit code 0"):
        bhead = _bash_binary_head(sig[1])
        if bhead:
          recent_failed_bins.append(bhead)
          if len(recent_failed_bins) > 6:
            del recent_failed_bins[:-6]
          bin_fails = sum(1 for b in recent_failed_bins if b == bhead)
      elif sig[0] == "bash":
        recent_failed_bins.clear()
      return (
          out_text
          + extra_hint
          + _loop_breaker_hint(
              sig[0],
              sig[1],
              out_text,
              rep_count,
              read_only=read_only,
              same_bin_fails=bin_fails,
              inline_py_streak=inline_py_streak,
              workdir=session.workdir,
          )
      )

    async def _exec_with_guards(fn_obj: dict[str, Any]) -> str:
      nonlocal consecutive_fail_streak
      sig = _call_sig(fn_obj)
      if (
          last_failed
          and sig == last_sig
          and consecutive_fail_streak >= 2
      ):
        consecutive_fail_streak += 1
        role_tip = (
            "Emit your concise contract or verification verdict now."
            if read_only
            else (
                "Create or fix the target file with `write_file`/`edit_file`,"
                " or run a genuinely different command first."
            )
        )
        return (
            f"[HARNESS LOOP BREAKER — DUPLICATE CALL BLOCKED] You invoked"
            f" `{sig[0]}` with identical failing arguments"
            f" {consecutive_fail_streak} times in a row without modifying any"
            f" file. Previous error: {last_err_snippet or 'non-zero exit'}. "
            + role_tip
        )
      out_text = await run_tool(
          session,
          fn_obj,
          mcp_registry,
          read_only=read_only,
          until=until,
      )
      return _record_and_hint(fn_obj, out_text)

    if prompt_calls:
      turn.pop("tool_calls", None)
      messages.append(turn)
      response_blocks: list[str] = []
      for call in prompt_calls:
        fn = call["function"]
        await session.log(f"{fn['name']} {str(fn.get('arguments', ''))[:200]}")
        content = await _exec_with_guards(fn)
        response_blocks.append(
            f"<tool_response name=\"{fn['name']}\">\n{content}\n</tool_response>"
        )
      now_left = session.time_left()
      footer = ""
      if now_left is not None:
        mins = max(0, int((now_left - until) // 60))
        footer = f"\n[{mins} minutes left for this step]"
      messages.append({
          "role": "user",
          "content": "\n\n".join(response_blocks) + footer,
      })
      continue

    messages.append(turn)
    for call in turn["tool_calls"]:
      fn = call["function"]
      await session.log(f"{fn['name']} {str(fn.get('arguments', ''))[:200]}")
      content = await _exec_with_guards(fn)
      messages.append({
          "role": "tool",
          "tool_call_id": call["id"],
          "content": content,
      })

    now_left = session.time_left()
    if now_left is not None and messages[-1]["role"] == "tool":
      mins = max(0, int((now_left - until) // 60))
      messages[-1]["content"] += f"\n[{mins} minutes left for this step]"


async def solve(
    session: taskbridge.Session,
    *,
    chat_fn: ChatFn | None = None,
    model: str | None = None,
    effort: str | None = None,
    retry_waits: tuple[float, ...] = RETRY_WAITS,
) -> str:
  """Executes the 4-stage PE-Gate workflow for a task session."""
  total = session.time_left()
  # Scale wrap-up & step margins down smoothly on short smoke/MCP tasks while
  # preserving full 240s/120s margins on 6-hour PLE tasks.
  eff_wrap_up = (
      float(WRAP_UP_SEC)
      if total is None
      else min(float(WRAP_UP_SEC), max(15.0, total * 0.12))
  )
  eff_min_step = (
      float(MIN_STEP_SEC)
      if total is None
      else min(float(MIN_STEP_SEC), max(15.0, total * 0.08))
  )

  def until(share: float) -> float:
    return 0.0 if total is None else total * share

  def time_for(wrap_up_threshold: float) -> bool:
    left = session.time_left()
    return left is None or (left - wrap_up_threshold) >= eff_min_step

  model_name = model or get_model()
  compat = ModelCompatState(
      effort=get_effort(model_name) if effort is None else effort
  )

  mcp_registry = await discover_mcp_tools(session)
  all_tools, worker_mcp_note = mcp_registry.tools_for(read_only=False)
  ro_tools, ro_mcp_note = mcp_registry.tools_for(read_only=True)

  task = session.instruction

  # Stage 1: Contract Planner (read-only)
  # Ensure short tasks (< 600s) still give Planner enough time for at least one
  # reasoning turn while keeping PLAN_SHARE=0.10 on full 6-hour PLE tasks.
  plan_until = (
      0.0
      if total is None
      else max(
          until(CHECK_SHARE) + eff_min_step,
          total - max(total * PLAN_SHARE, min(55.0, total * 0.22)),
      )
  )
  plan = await run_agent(
      session,
      conversation(PLANNER_SYSTEM, session, task, mcp_note=ro_mcp_note),
      ro_tools,
      plan_until,
      mcp_registry,
      read_only=True,
      final=False,
      wrap_up_cap=eff_wrap_up,
      max_tool_turns=PLANNER_MAX_TURNS,
      compat=compat,
      chat_fn=chat_fn,
      model=model_name,
      retry_waits=retry_waits,
  )
  deliverable_paths = extract_deliverable_paths(plan, task, session.workdir)
  await session.log(
      f"contract deliverables={deliverable_paths} | plan={plan[:800]}"
  )

  # Stage 2: Originator / Worker (all tools + Anti-Premature-Exit Gate)
  work_msgs = conversation(
      WORKER_SYSTEM,
      session,
      f"{task}\n\n## Engineering Contract\n{plan}",
      mcp_note=worker_mcp_note,
  )
  summary = await run_agent(
      session,
      work_msgs,
      all_tools,
      until(CHECK_SHARE),
      mcp_registry,
      read_only=False,
      final=True,
      deliverable_paths=deliverable_paths,
      wrap_up_cap=eff_wrap_up,
      compat=compat,
      chat_fn=chat_fn,
      model=model_name,
      retry_waits=retry_waits,
  )

  # Stage 3 & 4: Deterministic Pre-Flight Audit + Independent Fresh-Context Checker
  for round_idx in range(1, MAX_FIX_ROUNDS + 1):
    # Round 1 reserves half the checker share for Fix Round 1 + Round 2;
    # Round 2+ runs as long as sufficient time remains before `eff_wrap_up`.
    check_threshold = (
        until(CHECK_SHARE / 2.0) if round_idx == 1 else eff_wrap_up
    )
    if not time_for(check_threshold):
      break

    audit_report = await preflight_audit(session, deliverable_paths)
    await session.log(f"round {round_idx} {audit_report[:800]}")

    review_prompt = (
        f"## Original Task\n{task}\n\n"
        f"## Engineering Contract\n{plan}\n\n"
        f"## Deterministic Pre-Flight Container Audit\n{audit_report}\n\n"
        f"## Originator's Summary\n{summary}"
    )
    verdict = await run_agent(
        session,
        conversation(
            VERIFIER_SYSTEM, session, review_prompt, mcp_note=ro_mcp_note
        ),
        ro_tools,
        check_threshold,
        mcp_registry,
        read_only=True,
        final=False,
        wrap_up_cap=eff_wrap_up,
        max_tool_turns=CHECKER_MAX_TURNS,
        compat=compat,
        chat_fn=chat_fn,
        model=model_name,
        retry_waits=retry_waits,
    )
    await session.log(f"checker round {round_idx}: {verdict[:1000]}")

    checker_passed = visible(verdict).strip("*_.` \r\n\t").upper() in (
        "",
        "PASS",
    )
    hard_defects = parse_preflight_defects(audit_report)
    if checker_passed and not hard_defects:
      break
    if checker_passed:
      await session.log(
          f"round {round_idx}: deterministic Pre-Flight Audit VETOED Checker PASS"
          f" ({len(hard_defects)} defect(s))"
      )
      defect_lines = "\n".join(
          f"{i}. [CRITICAL / G=0 RISK] {d}"
          for i, d in enumerate(hard_defects, 1)
      )
      verdict = (
          "Deterministic Pre-Flight Container Audit detected hard structural"
          " defect(s) that override Checker PASS:\n"
          f"{defect_lines}\n"
          "Fix every flagged issue before finishing."
      )

    if not time_for(eff_wrap_up):
      break

    # Remove any stale WRAP_UP_MSG left at the tail if Stage 2 timed out on wrap-up
    if work_msgs and work_msgs[-1] == WRAP_UP_MSG:
      work_msgs.pop()

    work_msgs.append({
        "role": "user",
        "content": (
            f"INDEPENDENT PE CHECKER (Round {round_idx}) FOUND DEFECTS:\n\n"
            f"{verdict}\n\n"
            f"Pre-Flight Container Audit:\n{audit_report}\n\n"
            "Fix every `[CRITICAL / G=0 RISK]` and `[MAJOR]` defect now,"
            " re-verify the deliverables on disk, and reply with your updated"
            " summary."
        ),
    })
    # Reserve room for Round 2 verification on long tasks without starving short ones.
    left_now = session.time_left()
    r2_reserve = max(eff_wrap_up, until(CHECK_SHARE / 4.0))
    fix_until = (
        r2_reserve
        if (
            round_idx < MAX_FIX_ROUNDS
            and left_now is not None
            and (left_now - r2_reserve) >= eff_min_step
        )
        else eff_wrap_up
    )
    summary = (
        await run_agent(
            session,
            work_msgs,
            all_tools,
            fix_until,
            mcp_registry,
            read_only=False,
            final=True,
            deliverable_paths=deliverable_paths,
            wrap_up_cap=eff_wrap_up,
            compat=compat,
            chat_fn=chat_fn,
            model=model_name,
            retry_waits=retry_waits,
        )
        or summary
    )

  return summary or session.final_message or "(stopped without a final message)"
