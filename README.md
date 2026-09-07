# Stateful Agent Orchestration, LangGraph & Hybrid RAG Pipelines

Stateful Agent Orchestration, LangGraph & Hybrid RAG Pipelines — curated by Dust Arrow Stable (@DustArrowStable) covering langgraph, langchain, langchain-kit, rag.

- **Repository**: `DustArrowStable/langgraph-rag-workflows`
- **Skills**: 7 domain-native Agent Skills
- **Stacks**: Python / Hybrid BM25 + Dense Vector Retrieval & Reciprocal Rank Fusion (1), Python / Hybrid Dense HNSW + Sparse BM25 Retrieval, Reciprocal Rank Fusion & ACL Pre-Filters (1), Python / LLM Evaluation Harness, Schema Grading & CI Quality Gates (1), Python / LangChain Core (`langchain_core` LCEL, Pydantic & Callbacks) (1), Python / LangChain LCEL Runnables, Strict Structured Outputs & Model Fallbacks (1), Python / LangGraph (`StateGraph`, Checkpointing & `interrupt` Human Gates) (1), TypeScript / Provider-Agnostic AI Gateway, Circuit Breaker & Cost Guardrails (1)
- **Diagnostic Runtime**: Node.js ESM built-ins only (`node:fs`, `node:path`) — zero external dependencies, zero network calls, zero subprocesses
- **License**: [MIT](./LICENSE)

## Quick Install

Install the full skill pack with the Agent Skills CLI:

```bash
npx skills add DustArrowStable/langgraph-rag-workflows
```

List available skills or install specific skills selectively:

```bash
npx skills add DustArrowStable/langgraph-rag-workflows --list
npx skills add DustArrowStable/langgraph-rag-workflows --skill langgraph
npx skills add DustArrowStable/langgraph-rag-workflows --skill langgraph --skill langchain
```

## Skills Catalog

| # | Skill | Title | Category | Stack Profile | Diagnostic Script | Install Command |
| ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | [`langgraph`](./skills/langgraph/SKILL.md) | LangGraph | Agent Orchestration Frameworks | Python / LangGraph (`StateGraph`, Checkpointing & `interrupt` Human Gates) | [`check-langgraph.mjs`](./skills/langgraph/scripts/check-langgraph.mjs) | `npx skills add DustArrowStable/langgraph-rag-workflows --skill langgraph` |
| 2 | [`langchain`](./skills/langchain/SKILL.md) | LangChain | LLM SDKs & Frameworks | Python / LangChain Core (`langchain_core` LCEL, Pydantic & Callbacks) | [`check-langchain.mjs`](./skills/langchain/scripts/check-langchain.mjs) | `npx skills add DustArrowStable/langgraph-rag-workflows --skill langchain` |
| 3 | [`langchain-kit`](./skills/langchain-kit/SKILL.md) | LangChain Kit | LLM Orchestration & RAG | Python / LangChain LCEL Runnables, Strict Structured Outputs & Model Fallbacks | [`check-langchain-kit.mjs`](./skills/langchain-kit/scripts/check-langchain-kit.mjs) | `npx skills add DustArrowStable/langgraph-rag-workflows --skill langchain-kit` |
| 4 | [`rag`](./skills/rag/SKILL.md) | RAG | Retrieval & Agent Patterns | Python / Hybrid BM25 + Dense Vector Retrieval & Reciprocal Rank Fusion | [`check-rag.mjs`](./skills/rag/scripts/check-rag.mjs) | `npx skills add DustArrowStable/langgraph-rag-workflows --skill rag` |
| 5 | [`vector-database`](./skills/vector-database/SKILL.md) | Vector Database | Vector And ML Data | Python / Hybrid Dense HNSW + Sparse BM25 Retrieval, Reciprocal Rank Fusion & ACL Pre-Filters | [`check-vector-database.mjs`](./skills/vector-database/scripts/check-vector-database.mjs) | `npx skills add DustArrowStable/langgraph-rag-workflows --skill vector-database` |
| 6 | [`llm`](./skills/llm/SKILL.md) | LLM | AI Engineering Core | Python / LLM Evaluation Harness, Schema Grading & CI Quality Gates | [`check-llm.mjs`](./skills/llm/scripts/check-llm.mjs) | `npx skills add DustArrowStable/langgraph-rag-workflows --skill llm` |
| 7 | [`ai`](./skills/ai/SKILL.md) | AI | AI Engineering Core | TypeScript / Provider-Agnostic AI Gateway, Circuit Breaker & Cost Guardrails | [`check-ai.mjs`](./skills/ai/scripts/check-ai.mjs) | `npx skills add DustArrowStable/langgraph-rag-workflows --skill ai` |

## Skill Summaries & References

| Skill | Summary | References |
| :--- | :--- | :--- |
| [`langgraph`](./skills/langgraph/SKILL.md) | Production LangGraph stateful workflow architecture covering typed reducer state schemas, deterministic conditional edges, durable thread checkpointing, `interrupt()` approval gates, and recursion caps. | [Architecture](./skills/langgraph/references/architecture-rules.md) · [Checklist](./skills/langgraph/references/verification-checklist.md) |
| [`langchain`](./skills/langchain/SKILL.md) | Production LangChain Core (LCEL) architecture covering composable Runnable pipelines, `with_structured_output(include_raw=True)`, retry/fallback chains, bounded batch concurrency, and callback telemetry. | [Architecture](./skills/langchain/references/architecture-rules.md) · [Checklist](./skills/langchain/references/verification-checklist.md) |
| [`langchain-kit`](./skills/langchain-kit/SKILL.md) | Production LangChain v0.3 orchestration kit composing LCEL `RunnableLambda` pipelines with strict Pydantic JSON-schema extraction, bounded RAG context budgeting, retries, and provider fallbacks. | [Architecture](./skills/langchain-kit/references/architecture-rules.md) · [Checklist](./skills/langchain-kit/references/verification-checklist.md) |
| [`rag`](./skills/rag/SKILL.md) | Production Retrieval-Augmented Generation (RAG) architecture covering structure-aware chunking, tenant ACL pre-filtering, hybrid BM25 + dense Reciprocal Rank Fusion (RRF), and grounded abstention gates. | [Architecture](./skills/rag/references/architecture-rules.md) · [Checklist](./skills/rag/references/verification-checklist.md) |
| [`vector-database`](./skills/vector-database/SKILL.md) | Production vector database engineering covering strict dimension/L2-norm validation, mandatory tenant/ACL pre-filtering, HNSW `ef_search` recall tuning, and deterministic Reciprocal Rank Fusion (RRF) hybrid search. | [Architecture](./skills/vector-database/references/architecture-rules.md) · [Checklist](./skills/vector-database/references/verification-checklist.md) |
| [`llm`](./skills/llm/SKILL.md) | Production LLM engineering patterns covering golden evaluation datasets, exact schema conformance grading, grounded citation checks, latency percentile budgets, and fail-closed CI release gates. | [Architecture](./skills/llm/references/architecture-rules.md) · [Checklist](./skills/llm/references/verification-checklist.md) |
| [`ai`](./skills/ai/SKILL.md) | Production AI engineering architecture covering provider-agnostic model routing, sliding-window circuit breakers, per-tenant tokens and spend budgets, deterministic fallback tiers, and latency telemetry. | [Architecture](./skills/ai/references/architecture-rules.md) · [Checklist](./skills/ai/references/verification-checklist.md) |

## Repository Layout

Every skill lives under `skills/<slug>/` with five self-contained files:

```text
langgraph-rag-workflows/
├── README.md
├── LICENSE
├── .gitignore
└── skills/
    └── langgraph/
        ├── SKILL.md
        ├── package.json
        ├── scripts/check-langgraph.mjs
        └── references/
            ├── architecture-rules.md
            └── verification-checklist.md
```

## Local Verification

Every diagnostic script runs directly with Node.js (zero `npm install` required) and supports `--json`, `--strict`, `--schema`, and `--cwd <dir>`:

```bash
node --check skills/langgraph/scripts/check-langgraph.mjs
node skills/langgraph/scripts/check-langgraph.mjs --json --cwd .
node skills/langgraph/scripts/check-langgraph.mjs --schema --cwd .
```

## License

MIT — Copyright (c) Dust Arrow Stable. See [LICENSE](./LICENSE).
