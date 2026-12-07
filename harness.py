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

"""PE-Gate Harness: Contract-Planned, Pre-Flight Audited, Fresh-Context Verified.

Four-stage, model-agnostic engineering harness built for Physical-Engineering's
Last Exam (PLE) over `taskbridge`:

1. Contract Planner (read-only + read-only MCP):
   Inspects workspace files and extracts an Engineering Contract listing exact
   deliverable paths, formats, governing hard constraints (G=1 safety/code
   gates), calculation methods, and independent verification checks.
2. Originator / Worker (full tools + MCP + Anti-Premature-Exit Gate):
   Executes calculations via code, checkpoints a valid minimum-viable
   deliverable package before deep optimization, and is guarded by a
   deterministic Deliverable-Presence & Unfinished-Intent Gate so the agent
   cannot silently abandon a task with zero deliverables.
3. Deterministic Pre-Flight Container Audit (0 model tokens):
   Runs a generic container check over contracted deliverables (existence,
   non-zero bytes, ZIP/DOCX/XLSX archive integrity, Python syntax compilation,
   JSON/CSV structural validity) before calling the Checker LLM.
4. Independent Fresh-Context PE Checker + Bounded Fix Loop (read-only):
   Starts a clean conversation with zero Worker trace to prevent shared-context
   confirmation bias, independently recomputes governing constraints and checks
   all deliverables, and either replies `PASS` or returns numbered `[CRITICAL]`
   / `[MAJOR]` defects for targeted remediation (up to `MAX_FIX_ROUNDS`).

Zero task-specific hard-coding; compatible with all 11 `google-cloud/*` models
and local OpenAI-compatible endpoints (e.g., Ollama `qwen3:8b`, `gemma3:4b`).
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import re
import shlex
from typing import Any, Awaitable, Callable

import taskbridge

# Model reasoning effort defaults: `max` for Claude/GLM/GPT-6/DeepSeek-V4,
# `high` for Gemini/gpt-oss, omitted for local models when REASONING_EFFORT=none
# or MODEL_API starts with openai-compatible/.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
WRAP_UP_SEC = int(os.environ.get("PE_GATE_WRAP_UP_SEC", "240"))
RESULT_CHARS = int(os.environ.get("PE_GATE_RESULT_CHARS", "20000"))
RETRY_WAITS = (5, 15, 30, 60, 120)
CUT_KEEP = 1000
MAX_NUDGES = 3
MAX_GATE_NUDGES = int(os.environ.get("PE_GATE_MAX_GATE_NUDGES", "3"))
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))

PLAN_SHARE = float(os.environ.get("PE_GATE_PLAN_SHARE", "0.10"))
CHECK_SHARE = float(os.environ.get("PE_GATE_CHECK_SHARE", "0.28"))
MIN_STEP_SEC = int(os.environ.get("PE_GATE_MIN_STEP_SEC", "120"))
MAX_FIX_ROUNDS = int(os.environ.get("PE_GATE_MAX_FIX_ROUNDS", "2"))

CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)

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

WRAP_UP_MSG = {
    "role": "user",
    "content": (
        "Time is up for this step. Stop calling tools and reply concisely with"
        " your current findings, exact deliverable paths written so far, and"
        " key numerical results."
    ),
}

PLANNER_SYSTEM = """You are a senior licensed Professional Engineer (PE) scoping a task in an isolated Linux container with no internet access (bash starts in {workdir}).
Inspect the task files and any read-only MCP services, but DO NOT create, modify, or delete any file or remote record.

Reply with a concise, actionable Engineering Contract using these exact headings:

## DELIVERABLES
List every required output file on its own bullet line starting with its exact absolute container path:
- /exact/path/to/file.ext | format | required contents/schema
(If the task also expects a substantive final message or database/MCP action, note that separately.)

## HARD_CONSTRAINTS
List every safety, feasibility, code, unit, schema, licensing, and archive-structure requirement whose violation would fail an engineering review (G=0 hard-constraint cliff).

## DATA_AND_METHOD
Summarize primary input files, governing standards/tables, unit conventions, and the deterministic computation sequence.

## INDEPENDENT_VERIFICATION_CHECKS
List the exact calculations, boundary checks, and file-integrity inspections an independent checker must recompute from primary documents."""

WORKER_SYSTEM = """You are an expert licensed Professional Engineer executing a task in an isolated Linux container with no internet access (bash starts in {workdir}).
An Engineering Contract follows the task prompt; use it, and correct it wherever primary task documents disagree.

Operating discipline:
1. Compute with Python/code, never by hand. Explicitly verify unit conversions (SI vs Imperial) and sign conventions.
2. Milestone-first packaging: as soon as you have a feasible, hard-constraint-compliant solution, write and validate the complete deliverable files at their exact target paths BEFORE spending remaining budget on secondary cost/sensitivity optimization. Never leave target output paths empty or missing.
3. If an API/service returns an error (e.g., auth/permission), inspect local configs, environment variables, MCP tools, or alternative local files rather than stopping early.
4. Before replying without tool calls, confirm every required deliverable exists on disk, is non-empty, opens cleanly, and satisfies every hard constraint.
5. Finish by replying without tool calls: summarize each deliverable path, format, compliance with hard constraints, and key computed results."""

VERIFIER_SYSTEM = """You are an independent PE Checker performing a cold QA/QC review in a Linux container (bash starts in {workdir}).
You have NOT seen the originator's working steps or scripts. You are given ONLY: the original task, the Engineering Contract, a deterministic Pre-Flight Container Audit, and the originator's summary.

Rules:
- DO NOT create, modify, or delete any file or remote state.
- Open every deliverable and the primary source documents with your read-only tools.
- Independently verify:
  1. Exact deliverable paths, non-empty sizes, archive/workbook/script integrity, and required filenames/columns/sheets.
  2. Every HARD CONSTRAINT (G=1 safety, feasibility, code clauses, clearances, limits, unit consistency, formula roll-ups, required dispositions). Recompute governing numbers with fresh Python commands from primary inputs rather than trusting the summary.
  3. Any discrepancies flagged in the Pre-Flight Audit.
- If every deliverable and hard constraint holds without material gaps, reply with the single word:
PASS
- Otherwise, reply with a concise numbered defect list tagging each item `[CRITICAL / G=0 RISK]` or `[MAJOR]`, citing the exact file, rule/equation, observed value, and required fix."""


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
        "Create or overwrite a file in the task container (creates parents).",
        {
            "path": {"type": "string"},
            "content": {"type": "string"},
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


@dataclasses.dataclass
class MCPBinding:
  """Mapping from an exposed OpenAI tool name to an MCP server tool."""

  exposed_name: str
  server_name: str
  tool_name: str
  client: taskbridge.MCPClient
  schema: dict[str, Any]
  read_only: bool


def _slug(text: str, limit: int = 24) -> str:
  cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_") or "tool"
  return cleaned[:limit]


def _is_readonly_mcp(tool_name: str, description: str) -> bool:
  low = f"{tool_name} {description}".lower()
  if any(
      w in tool_name.lower()
      for w in ("create", "write", "update", "delete", "remove", "post", "put", "patch", "send", "set", "add", "close")
  ):
    return False
  return any(
      tool_name.lower().startswith(p) or f"_{p}" in tool_name.lower()
      for p in READ_ONLY_MCP_HINTS
  ) or "read-only" in low


def _normalize_mcp_schema(raw: dict[str, Any]) -> dict[str, Any]:
  if not isinstance(raw, dict) or raw.get("type") != "object":
    return {"type": "object", "properties": {}, "required": []}
  props = raw.get("properties")
  req = raw.get("required")
  return {
      "type": "object",
      "properties": props if isinstance(props, dict) else {},
      "required": [r for r in req if isinstance(r, str)] if isinstance(req, list) else [],
  }


async def discover_mcp_tools(
    session: taskbridge.Session,
) -> dict[str, MCPBinding]:
  """Connects to each task MCP server and returns discovered tool bindings."""
  bindings: dict[str, MCPBinding] = {}
  used_names: set[str] = {t["function"]["name"] for t in CORE_TOOLS}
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
      await session.log(f"mcp[{sname}] discovery skipped: {type(exc).__name__}: {exc}")
      continue
    for t in tools:
      tname = t["name"]
      base = f"mcp__{_slug(sname, 18)}__{_slug(tname, 36)}"[:64]
      exposed = base
      idx = 2
      while exposed in used_names:
        suffix = f"_{idx}"
        exposed = base[: 64 - len(suffix)] + suffix
        idx += 1
      used_names.add(exposed)
      desc = (t.get("description") or f"MCP tool {tname} on {sname}").strip()
      schema = _normalize_mcp_schema(t.get("inputSchema") or {})
      bindings[exposed] = MCPBinding(
          exposed_name=exposed,
          server_name=sname,
          tool_name=tname,
          client=client,
          schema=schema,
          read_only=_is_readonly_mcp(tname, desc),
      )
      bindings[exposed].schema = {
          "type": "function",
          "function": {
              "name": exposed,
              "description": f"[MCP:{sname}] {desc}"[:500],
              "parameters": schema,
          },
      }
  if bindings:
    await session.log(
        f"mcp: discovered {len(bindings)} tools"
        f" ({sum(1 for b in bindings.values() if b.read_only)} read-only)"
    )
  return bindings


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


def extract_deliverable_paths(plan_text: str, instruction_text: str) -> list[str]:
  """Extracts unique absolute file paths from the Planner's DELIVERABLES contract.

  Falls back to explicit output/submission paths in the task instruction if the
  Planner omitted a bulleted path list. Strictly generic (zero task names).
  """
  found: list[str] = []
  seen: set[str] = set()

  def _add(raw_path: str) -> None:
    p = raw_path.strip("`\"'()[]<>,;:")
    if not p.startswith("/") or len(p) < 4 or " " in p:
      return
    if p.endswith("/") or "*" in p or "{" in p or "}" in p:
      return
    # Require a plausible filename with an extension (or explicit output file)
    leaf = p.rsplit("/", 1)[-1]
    if "." not in leaf:
      return
    if p not in seen:
      seen.add(p)
      found.append(p)

  # 1) Parse the ## DELIVERABLES section of the planner's contract
  m = re.search(
      r"##\s*DELIVERABLES\b(.*?)(?=\n##\s+[A-Z_]|\Z)",
      plan_text or "",
      re.S | re.I,
  )
  if m:
    block = m.group(1)
    for line in block.splitlines():
      for match in re.findall(r"(/[A-Za-z0-9._/\-]+)", line):
        _add(match)

  # 2) Fallback: explicit output/submission file paths in the raw instruction
  if not found and instruction_text:
    for match in re.findall(
        r"(/[A-Za-z0-9._/\-]*(?:output|submission|deliverable)[A-Za-z0-9._/\-]*\.[A-Za-z0-9]{1,8})",
        instruction_text,
        re.I,
    ):
      _add(match)

  return found[:12]


def looks_unfinished(text: str) -> bool:
  """Detects short, mid-investigation replies that stopped without finishing."""
  cleaned = (text or "").strip()
  if not cleaned:
    return True
  if len(cleaned) <= 600 and UNFINISHED_INTENT_RE.search(cleaned):
    return True
  return False


def _format_mcp_result(res: dict[str, Any]) -> str:
  content = res.get("content")
  if isinstance(content, list):
    parts = []
    for item in content:
      if isinstance(item, dict) and isinstance(item.get("text"), str):
        parts.append(item["text"])
      else:
        parts.append(json.dumps(item, ensure_ascii=False))
    text = "\n".join(parts)
  else:
    text = json.dumps(res, ensure_ascii=False)
  if res.get("isError"):
    return f"mcp error: {text}"
  return text


async def run_tool(
    session: taskbridge.Session,
    fn: dict[str, Any],
    mcp_bindings: dict[str, MCPBinding],
) -> str:
  """Executes one tool call against the container or an MCP server."""
  name = fn["name"]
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
      timeout = args.get("timeout_sec", 120)
      result = await session.exec(args["command"], timeout_sec=timeout)
      status = f"exit code {result['exit_code']}"
      if result.get("timed_out"):
        status += " (TIMED OUT)"
      return clip(f"{status}\n{result['output']}")

    if name == "read_file":
      raw = (await session.read_file(args["path"])).decode("utf-8", "replace")
      start = args.get("start_line")
      end = args.get("end_line")
      if isinstance(start, int) or isinstance(end, int):
        lines = raw.splitlines(keepends=True)
        lo = max(1, start) - 1 if isinstance(start, int) else 0
        hi = min(len(lines), end) if isinstance(end, int) else len(lines)
        sliced = "".join(lines[lo:hi])
        return clip(f"[lines {lo + 1}-{hi} of {len(lines)}]\n{sliced}")
      return clip(raw)

    if name == "write_file":
      size = await session.write_file(args["path"], args["content"])
      return f"wrote {size} bytes to {args['path']}"

    if name == "edit_file":
      path = args["path"]
      old_text = args["old_text"]
      new_text = args["new_text"]
      replace_all = bool(args.get("replace_all", False))
      if not old_text:
        return "error: old_text must be non-empty"
      raw = (await session.read_file(path)).decode("utf-8", "replace")
      count = raw.count(old_text)
      if count == 0:
        return f"error: old_text not found in {path}"
      if count > 1 and not replace_all:
        return (
            f"error: old_text appears {count} times in {path}; provide more"
            " context or set replace_all=true"
        )
      updated = (
          raw.replace(old_text, new_text)
          if replace_all
          else raw.replace(old_text, new_text, 1)
      )
      size = await session.write_file(path, updated)
      return f"edited {path} ({count if replace_all else 1} replacement(s), {size} bytes)"

    if name in mcp_bindings:
      binding = mcp_bindings[name]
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
      + "; do if [ ! -s \"$p\" ]; then printf '%s\\n' \"$p\"; fi; done"
  )
  try:
    res = await session.exec(cmd, timeout_sec=30)
  except taskbridge.TaskError:
    return []
  missing = [
      line.strip()
      for line in (res.get("output") or "").splitlines()
      if line.strip()
  ]
  return missing


async def preflight_audit(
    session: taskbridge.Session, paths: list[str]
) -> str:
  """Runs a 0-token deterministic integrity audit on contracted deliverables."""
  if not paths:
    return "Pre-Flight Audit: no explicit file paths extracted from contract."
  py_script = (
      "import json, os, py_compile, sys, zipfile, csv\n"
      "rows = []\n"
      "for p in sys.argv[1:]:\n"
      "  if not os.path.exists(p):\n"
      "    rows.append({'path': p, 'status': 'MISSING'})\n"
      "    continue\n"
      "  sz = os.path.getsize(p)\n"
      "  rec = {'path': p, 'bytes': sz, 'status': 'OK' if sz > 0 else 'EMPTY'}\n"
      "  ext = os.path.splitext(p)[1].lower()\n"
      "  try:\n"
      "    if ext in ('.zip', '.docx', '.xlsx') and sz > 0:\n"
      "      with zipfile.ZipFile(p) as zf:\n"
      "        bad = zf.testzip()\n"
      "        infos = zf.infolist()\n"
      "        zeros = [i.filename for i in infos if not i.is_dir() and i.file_size == 0]\n"
      "        rec['zip_members'] = len(infos)\n"
      "        if ext == '.zip':\n"
      "          rec['members'] = [i.filename for i in infos[:30]]\n"
      "        if bad is not None:\n"
      "          rec['status'] = f'CORRUPT_ZIP:{bad}'\n"
      "        elif zeros:\n"
      "          rec['zero_byte_members'] = zeros[:10]\n"
      "    elif ext == '.py' and sz > 0:\n"
      "      py_compile.compile(p, doraise=True)\n"
      "      rec['py_syntax'] = 'OK'\n"
      "    elif ext == '.json' and sz > 0:\n"
      "      with open(p, encoding='utf-8') as f:\n"
      "        json.load(f)\n"
      "      rec['json'] = 'OK'\n"
      "    elif ext == '.csv' and sz > 0:\n"
      "      with open(p, encoding='utf-8', newline='') as f:\n"
      "        r = list(csv.reader(f))\n"
      "      rec['csv_rows'] = len(r)\n"
      "      rec['csv_cols'] = len(r[0]) if r else 0\n"
      "  except Exception as e:\n"
      "    rec['status'] = f'CHECK_FAIL:{type(e).__name__}:{str(e)[:120]}'\n"
      "  rows.append(rec)\n"
      "print(json.dumps(rows, indent=2))\n"
  )
  quoted = " ".join(shlex.quote(p) for p in paths)
  cmd = f"python3 -c {shlex.quote(py_script)} {quoted}"
  try:
    res = await session.exec(cmd, timeout_sec=60)
    out = (res.get("output") or "").strip()
    if res.get("exit_code") == 0 and out:
      return clip(f"Pre-Flight Container Audit:\n{out}", limit=8000)
    return f"Pre-Flight Container Audit warning (exit {res.get('exit_code')}): {out[:600]}"
  except taskbridge.TaskError as exc:
    return f"Pre-Flight Container Audit skipped: {exc}"


async def shorten(
    session: taskbridge.Session, messages: list[dict[str, Any]]
) -> bool:
  """Truncates oldest half of long tool outputs while preserving thinking blocks."""
  long_idx = [
      n
      for n, m in enumerate(messages)
      if m.get("role") == "tool" and len(str(m.get("content", ""))) > 2 * CUT_KEEP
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
) -> bool:
  """Handles context overflow (400) and transient API/network failures."""
  status = getattr(exc, "status_code", None)
  if status == 400 and CONTEXT_FULL.search(str(exc)):
    return await shorten(session, messages)
  wait = next(waits, None)
  if wait is None or not (
      status is None or status in (408, 409, 429) or status >= 500
  ):
    return False
  left = session.time_left()
  if left is not None and left > until:
    wait = min(wait, left - until)
  await session.log(
      f"model call failed ({str(exc)[:200]}); retrying in {wait:.0f} s"
  )
  await asyncio.sleep(max(0.0, wait))
  return True


def conversation(
    system: str, session: taskbridge.Session, prompt: str
) -> list[dict[str, Any]]:
  return [
      {"role": "system", "content": system.format(workdir=session.workdir)},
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
) -> Any:
  kwargs: dict[str, Any] = {
      "model": model,
      "messages": marked(messages, model),
      "tools": tools,
      "tool_choice": tool_choice,
      "max_completion_tokens": max_completion_tokens,
  }
  if effort is not None:
    kwargs["reasoning_effort"] = effort
  return await get_client().chat.completions.create(**kwargs)


async def run_agent(
    session: taskbridge.Session,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    until: float,
    mcp_bindings: dict[str, MCPBinding],
    *,
    final: bool = False,
    deliverable_paths: list[str] | None = None,
    chat_fn: ChatFn | None = None,
    model: str | None = None,
    effort: str | None = None,
    retry_waits: tuple[float, ...] = RETRY_WAITS,
) -> str:
  """Runs one tool-calling agent role with time-budgeting and premature-exit guard."""
  model_name = model or get_model()
  eff = get_effort(model_name) if effort is None else effort
  call_model = chat_fn or _default_chat

  nudges, gate_nudges, head = 0, 0, ""
  waits = iter(retry_waits)

  while True:
    left = session.time_left()
    wrap_up = left is not None and left < until
    if wrap_up and messages[-1:] != [WRAP_UP_MSG]:
      messages.append(dict(WRAP_UP_MSG))

    if left is None:
      timeout = None
    elif wrap_up:
      timeout = max(1.0, min(WRAP_UP_SEC, left))
    else:
      timeout = max(1.0, left - until)

    try:
      reply = await asyncio.wait_for(
          call_model(
              model=model_name,
              messages=messages,
              tools=tools,
              tool_choice="none" if wrap_up else "auto",
              effort=eff,
              max_completion_tokens=MAX_OUTPUT_TOKENS,
          ),
          timeout,
      )
    except asyncio.TimeoutError:
      if wrap_up:
        return head or session.final_message
      continue
    except Exception as exc:  # pylint: disable=broad-exception-caught
      if await recover(session, messages, exc, waits, until):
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

    choice = reply.choices[0]
    message = choice.message
    cut = choice.finish_reason == "length"
    text = head + (message.content or "")
    if final and text.strip():
      session.final_message = text.strip()

    # Preserve provider fields (e.g. Gemini thought_signature) verbatim.
    turn = (
        message.model_dump(exclude_none=True)
        if hasattr(message, "model_dump")
        else dict(message)
    )

    tool_calls = getattr(message, "tool_calls", None) or turn.get("tool_calls")
    if wrap_up or not tool_calls:
      turn.pop("tool_calls", None)
      if message.content:
        messages.append(turn)

      # Standard empty / cut-off reply nudge
      if not wrap_up and (cut or not message.content) and nudges < MAX_NUDGES:
        nudges, head = nudges + 1, text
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
      if (
          final
          and not wrap_up
          and gate_nudges < MAX_GATE_NUDGES
          and (left is None or left - until >= 60)
      ):
        missing = await check_deliverables_exist(
            session, deliverable_paths or []
        )
        unfinished = looks_unfinished(text)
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

      return text

    nudges, head = 0, ""
    messages.append(turn)
    for call in turn["tool_calls"]:
      fn = call["function"]
      await session.log(f"{fn['name']} {str(fn.get('arguments', ''))[:200]}")
      content = await run_tool(session, fn, mcp_bindings)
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

  def until(share: float) -> float:
    return 0.0 if total is None else total * share

  def time_for(wrap_up_threshold: float) -> bool:
    left = session.time_left()
    return left is None or (left - wrap_up_threshold) >= MIN_STEP_SEC

  mcp_bindings = await discover_mcp_tools(session)
  all_tools = CORE_TOOLS + [b.schema for b in mcp_bindings.values()]
  ro_tools = CORE_READ_ONLY + [
      b.schema for b in mcp_bindings.values() if b.read_only
  ]

  task = session.instruction

  # Stage 1: Contract Planner (read-only)
  plan = await run_agent(
      session,
      conversation(PLANNER_SYSTEM, session, task),
      ro_tools,
      until(1.0 - PLAN_SHARE),
      mcp_bindings,
      final=False,
      chat_fn=chat_fn,
      model=model,
      effort=effort,
      retry_waits=retry_waits,
  )
  deliverable_paths = extract_deliverable_paths(plan, task)
  await session.log(
      f"contract deliverables={deliverable_paths} | plan={plan[:800]}"
  )

  # Stage 2: Originator / Worker (all tools + Anti-Premature-Exit Gate)
  work_msgs = conversation(
      WORKER_SYSTEM,
      session,
      f"{task}\n\n## Engineering Contract\n{plan}",
  )
  summary = await run_agent(
      session,
      work_msgs,
      all_tools,
      until(CHECK_SHARE),
      mcp_bindings,
      final=True,
      deliverable_paths=deliverable_paths,
      chat_fn=chat_fn,
      model=model,
      effort=effort,
      retry_waits=retry_waits,
  )

  # Stage 3 & 4: Deterministic Pre-Flight Audit + Independent Fresh-Context Checker
  for round_idx in range(1, MAX_FIX_ROUNDS + 1):
    check_threshold = until(CHECK_SHARE / 2.0)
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
        conversation(VERIFIER_SYSTEM, session, review_prompt),
        ro_tools,
        check_threshold,
        mcp_bindings,
        final=False,
        chat_fn=chat_fn,
        model=model,
        effort=effort,
        retry_waits=retry_waits,
    )
    await session.log(f"checker round {round_idx}: {verdict[:1000]}")

    if verdict.strip("*_.` \r\n\t").upper() in ("", "PASS"):
      break

    if not time_for(WRAP_UP_SEC):
      break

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
    summary = (
        await run_agent(
            session,
            work_msgs,
            all_tools,
            WRAP_UP_SEC,
            mcp_bindings,
            final=True,
            deliverable_paths=deliverable_paths,
            chat_fn=chat_fn,
            model=model,
            effort=effort,
            retry_waits=retry_waits,
        )
        or summary
    )

  return summary or session.final_message or "(stopped without a final message)"
