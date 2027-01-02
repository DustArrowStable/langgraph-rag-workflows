# Langgraph Rag Workflows

[![Skills Registry](https://img.shields.io/badge/Skills_Registry-DustArrowStable%2Flanggraph-rag-workflows-0A66C2?logo=github)](https://skills.sh/DustArrowStable/langgraph-rag-workflows)
[![Agent Skills Spec](https://img.shields.io/badge/Agent_Skills-v1.12-blue)](https://skills.sh/DustArrowStable/langgraph-rag-workflows)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
[![Agents](https://img.shields.io/badge/Agents-Claude_Code_%7C_Cursor_%7C_Codex_%7C_Windsurf-6E56CF)](https://skills.sh/DustArrowStable/langgraph-rag-workflows)

Production-ready AI coding agent skills for **Langgraph Rag Workflows** (`langgraph`, `langchain`, `langchain-kit`, `rag`, `vector-database`, `llm`, `ai`), featuring deterministic workspace baseline diagnostics, architecture boundary rules, and pre-release verification checklists.

## Quick Install

Install any individual skill with the [`skills`](https://www.npmjs.com/package/skills) CLI:

```bash
npx skills add DustArrowStable/langgraph-rag-workflows@langgraph
```

Or install the complete repository pack:

```bash
npx skills add DustArrowStable/langgraph-rag-workflows
npx skills add DustArrowStable/langgraph-rag-workflows --skill langgraph --skill langchain
```

## Included Skills (7)

| # | Skill | Domain | Diagnostic Script | Install Command | Summary |
| ---: | :--- | :--- | :--- | :--- | :--- |
| 1 | **[`langgraph`](./skills/langgraph/SKILL.md)** | Agent Orchestration Frameworks | [`check-langgraph.mjs`](./skills/langgraph/scripts/check-langgraph.mjs) | `npx skills add DustArrowStable/langgraph-rag-workflows@langgraph` | Production LangGraph stateful workflow architecture covering typed reducer state schemas, deterministic conditional... |
| 2 | **[`langchain`](./skills/langchain/SKILL.md)** | LLM SDKs & Frameworks | [`check-langchain.mjs`](./skills/langchain/scripts/check-langchain.mjs) | `npx skills add DustArrowStable/langgraph-rag-workflows@langchain` | Production LangChain Core (LCEL) architecture covering composable Runnable pipelines, `with_structured_output(inclu... |
| 3 | **[`langchain-kit`](./skills/langchain-kit/SKILL.md)** | LLM Orchestration & RAG | [`check-langchain-kit.mjs`](./skills/langchain-kit/scripts/check-langchain-kit.mjs) | `npx skills add DustArrowStable/langgraph-rag-workflows@langchain-kit` | Production LangChain v0.3 orchestration kit composing LCEL `RunnableLambda` pipelines with strict Pydantic JSON-sch... |
| 4 | **[`rag`](./skills/rag/SKILL.md)** | Retrieval & Agent Patterns | [`check-rag.mjs`](./skills/rag/scripts/check-rag.mjs) | `npx skills add DustArrowStable/langgraph-rag-workflows@rag` | Production Retrieval-Augmented Generation (RAG) architecture covering structure-aware chunking, tenant ACL pre-filt... |
| 5 | **[`vector-database`](./skills/vector-database/SKILL.md)** | Vector And ML Data | [`check-vector-database.mjs`](./skills/vector-database/scripts/check-vector-database.mjs) | `npx skills add DustArrowStable/langgraph-rag-workflows@vector-database` | Production vector database engineering covering strict dimension/L2-norm validation, mandatory tenant/ACL pre-filte... |
| 6 | **[`llm`](./skills/llm/SKILL.md)** | AI Engineering Core | [`check-llm.mjs`](./skills/llm/scripts/check-llm.mjs) | `npx skills add DustArrowStable/langgraph-rag-workflows@llm` | Production LLM engineering patterns covering golden evaluation datasets, exact schema conformance grading, grounded... |
| 7 | **[`ai`](./skills/ai/SKILL.md)** | AI Engineering Core | [`check-ai.mjs`](./skills/ai/scripts/check-ai.mjs) | `npx skills add DustArrowStable/langgraph-rag-workflows@ai` | Production AI engineering architecture covering provider-agnostic model routing, sliding-window circuit breakers, p... |

## Workspace Diagnostics

Each skill includes a read-only Node.js ESM workspace inspector under `skills/<slug>/scripts/check-<slug>.mjs` supporting `--json`, `--strict`, `--schema`, and `--cwd <dir>`:

```bash
node skills/langgraph/scripts/check-langgraph.mjs --json
node skills/langgraph/scripts/check-langgraph.mjs --schema
```

## License

MIT License — see [LICENSE](./LICENSE) for details.
