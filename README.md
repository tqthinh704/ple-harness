# PE-Gate Harness (`pe-gate-harness`) — Kaggle PLE

A model-agnostic, 4-stage Professional-Engineering (PE) QA/QC agent harness for **Physical-Engineering's Last Exam (PLE)** built on the official `taskbridge` serve protocol.

## Architecture (PE-Gate v2.5)

1. **Contract Planner (Read-Only + Read-Only MCP, `max(10% budget, min(55s, 22%))`):** Inspects primary task files and outputs an Engineering Contract (`## DELIVERABLES`, `## HARD_CONSTRAINTS`, `## DATA_AND_METHOD`, `## INDEPENDENT_VERIFICATION_CHECKS`). Resolves absolute, workdir-relative, and Markdown-bold deliverable paths.
2. **Originator / Worker (Full Tools + Hybrid Direct/Catalog MCP + Anti-Premature-Exit Gate):** Computes with Python, packages a valid feasible deliverable early before secondary optimization, enforces binary read/write/edit guards (`BINARY_WRITE_EXTS` + NUL-byte detection), blocks protocol-violating NUL bytes locally, rejects no-op `edit_file` calls, recovers from transient empty `reply.choices`, breaks repeated identical tool-call thrashing (`[HARNESS LOOP BREAKER]`), and uses a deterministic Deliverable-Presence & Unfinished-Intent Gate (`check_deliverables_exist` + `looks_unfinished`) to prevent 0-deliverable premature exits.
3. **Zero-Write Deterministic Pre-Flight Container Audit + Structural Pass Veto (0 LLM tokens):** Executes `python3 -B` in-memory checks (zero `__pycache__` or temp disk writes) covering file existence, non-zero byte sizes, ZIP/DOCX/XLSX archive integrity & zero-byte members, Excel formula-error (`#REF!`, `#DIV/0!`, `#VALUE!`, `#NAME?`, `#N/A`, `#NUM!`, `#NULL!`, `#SPILL!`, `#CALC!`) and uncached-formula (`<f>` without `<v>`) scans both standalone and inside ZIPs, DOCX body+header+footer XML run-joined placeholder scans, nested ZIP JSON/PY/PDF/IFC/DXF checks (up to 100 members), and in-memory Python `compile()` checks. Structurally parses audit JSON (`parse_preflight_defects`) to veto erroneous Checker `PASS` verdicts with exact defect diagnostics.
4. **Independent Fresh-Context PE Checker + Bounded Fix Loop (Read-Only, up to 2 rounds):** Reviews deliverables in a brand-new conversation with zero Originator history (eliminating shared-context confirmation bias) to catch semantic `G=0` hard-constraint violations (`s = 0.4p + 0.6 G O'`), reserving Round-2 verification budget during Fix Round 1 and stripping stale wrap-up prompts.

## Hybrid MCP & Model Portability

- **Hybrid Direct/Catalog MCP:** Automatically exposes small MCP toolsets directly as `mcp__<server>__<tool>` (stripping `$schema` for strict validators) and switches to `mcp_find` + `mcp_call` catalog mode when a task server exceeds `128` tools or `40 KB` of schemas, honoring MCP 2025 `readOnlyHint`/`destructiveHint` annotations, supporting unique raw-tool-name resolution in `mcp_call`, and enforcing least-privilege read-only isolation for Planner and Checker roles in both modes.
- **Cross-Model Compatibility:** Configured for `google-cloud/gemini-4-neon` in `submission.yaml` and portable across all 11 `google-cloud/*` models (Claude prompt-cache markers, Gemini `thought_signature` preservation, adaptive HTTP 400 fallback for `max_tokens`/`reasoning_effort`/output limits) as well as local OpenAI-compatible models (Ollama `qwen3:8b` `<think>` stripping; automatic HTTP 400 `<tool_call>` prompt-tool fallback with balanced-JSON parsing for non-tool models like `gemma3:4b`) via `MODEL_NAME` / `OPENAI_BASE_URL` with zero code changes.

## License

Apache-2.0 (`LICENSE`).
