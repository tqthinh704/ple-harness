# PE-Gate Harness (`pe-gate-harness`) — Kaggle PLE

A model-agnostic, 4-stage Professional-Engineering (PE) QA/QC agent harness for **Physical-Engineering's Last Exam (PLE)** built on the official `taskbridge` serve protocol.

## Architecture

1. **Contract Planner (Read-Only + Read-Only MCP, 10% time budget):** Inspects primary task files and outputs an Engineering Contract (`## DELIVERABLES`, `## HARD_CONSTRAINTS`, `## DATA_AND_METHOD`, `## INDEPENDENT_VERIFICATION_CHECKS`).
2. **Originator / Worker (Full Tools + Dynamic MCP + Anti-Premature-Exit Gate):** Computes with Python, packages a valid feasible deliverable early before secondary optimization, and is guarded by a deterministic Deliverable-Presence & Unfinished-Intent Gate (`check_deliverables_exist` + `looks_unfinished`) to prevent 0-deliverable premature exits.
3. **Deterministic Pre-Flight Container Audit (0 LLM tokens):** Validates file existence, byte size, ZIP/DOCX/XLSX archive integrity, Python syntax (`py_compile`), JSON validity, and CSV dimensions before invoking the Checker LLM.
4. **Independent Fresh-Context PE Checker + Bounded Fix Loop (Read-Only, up to 2 rounds):** Reviews deliverables in a brand-new conversation with zero Originator history (eliminating shared-context confirmation bias) to catch `G=0` hard-constraint violations (`s = 0.4p + 0.6 G O'`).

## Model Portability

Configured for `google-cloud/gemini-4-neon` in `submission.yaml` and portable across all 11 `google-cloud/*` models (Claude prompt-cache markers, Gemini `thought_signature` preservation, adaptive `reasoning_effort`) as well as local OpenAI-compatible endpoints (e.g., Ollama `qwen3:8b`, `gemma3:4b`) via `MODEL_NAME` / `OPENAI_BASE_URL` with zero code changes.

## License

Apache-2.0 (`LICENSE`).
