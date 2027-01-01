# langgraph-rag-workflows — Workspace Agent Instructions

## Step 1 — Mandatory Workspace Baseline Check

Before generating, editing, or reviewing code in this workspace, run the bundled baseline verification script:

```console
node skills/langgraph/scripts/check-langgraph.mjs --json
```

If installed via `npx skills add DustArrowStable/langgraph-rag-workflows`, run:

```console
node .agents/skills/langgraph/scripts/check-langgraph.mjs --json
```
