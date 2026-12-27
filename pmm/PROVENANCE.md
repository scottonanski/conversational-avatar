# Kate's PMM: provenance

This directory is Kate's own, independent copy of the Persistent Mind Model runtime.
By default, K.A.T.E.'s PMM mode runs the unified SQLite Merkle-MemeGraph runtime in
`pmm/mind/` (`merkle_graph.py`, `cognition.py`, `engine.py`, `inspect.py`) against
`~/.local/state/kate-pmm/kate_mind.db`. Setting `KATE_PMM_LEGACY=1` selects the
original vendored oneshot CLI path (`app/chat/pmm.py` → `pmm/runtime/oneshot_cli.py`,
`experiment.db`). Neither path imports, executes, or reads anything from the standalone
PMM repository. Changes here do not affect the original PMM research, and changes there
do not affect Kate.

## Source

- Copied 2026-12-06 from `/home/scott/Development/persistent-mind-model-v1.0/pmm/`, taken as
  the working tree Kate was running at the time.
- Base commit `b36fd0ae5f51459277fc9397e93b2e4ccdd81491`, plus the working-tree changes present
  then. The three files that differ from that commit are `pmm/adapters/ollama_adapter.py` and
  `pmm/runtime/oneshot_cli.py` (spoken mode) and `pmm/tests/test_generation_results.py`.
- All 167 Python files, including the tests, were copied unchanged. [IMPORT_SHA256SUMS](IMPORT_SHA256SUMS)
  preserves the original checksum list from commit `89403e25b6600361fb8d4c51935acbf17bb08a92`.
- `LICENSE.md` is the PMM license, copied from the same repository.
- Not copied: the standalone repository's apps, docs, experiments and scripts, its `.env` and
  `.venv`, and any ledger.
- The standalone repository was not modified. Its `git status` was the same before and after.

## Checking the bundled runtime

Kate has since added a spoken dialogue adapter and the `mind/` package, and changed
the legacy adapters, prompts, turn handling and tests. [SOURCE_SHA256SUMS](SOURCE_SHA256SUMS)
covers the Python files shipped with this version of Kate. Run the same check as
the release workflow from the application root.

```bash
sha256sum --check --quiet pmm/SOURCE_SHA256SUMS
```

When changing bundled PMM code, review the changes and update the affected entries
in `SOURCE_SHA256SUMS`. Keep `IMPORT_SHA256SUMS` as the historical record.

## Runtime dependencies (avatar environment)

- `networkx` is the only third-party package a conversational turn loads (measured, see below).
- `rich` and `python-dotenv` are imported by `pmm/runtime/cli.py`. The autonomy kernel's
  embedding maintenance reaches that module, so both were installed into `float-eval/ff`.
- Not installed: `mcp`, used only by PMM's MCP server, and `openai`, needed only for the
  `openai:` and `opencode-go:` providers.

## Verification performed 2026-12-06

- The copied test suite was run under Kate's Python 3.10.20 from this directory: 476 passed,
  1 failed.
  - The failure is `test_adapters_opencode_go::test_missing_key_fails_at_call_time`. It needs the
    `openai` package, which Kate's providers don't use.
  - Five test files were not run, because they exercise standalone tooling Kate doesn't use:
    the MCP server, Codex integration, and a repository-level `tests/` helper. The files are
    `test_mcp_server`, `test_codex_integration`, `test_concept_ontology`,
    `test_runtime_memegraph_startup` and `test_stage3_writer_governance`.
- `float-eval/ff/bin/python -c "import pmm"`, run outside this directory, fails. So the only
  `pmm` the turn subprocess can import is this one (it runs with `cwd` set here and
  `PYTHONPATH` removed).
- An end-to-end run through `live/pmm.py` `managed_reply` drove two turns with Granite 4.2 8B on
  an isolated Ollama, against a copy of Kate's existing ledger. Both completed, and the hash chain
  verified afterwards (183 events, 0 breaks).
- Module footprint of one turn: 64 `pmm` modules, `networkx` the only third-party import, and
  0.28 s for import plus the turn with the LLM stubbed.

## Cognitive instructions

- **Default Merkle PMM (`pmm/mind/`):** System 1 dialogue loads Kate's shared conversational
  voice prompt from `config/prompts/chat.txt` and pairs it with Merkle-MemeGraph context
  rules in `pmm/mind/cognition.py`. System 2 background reflection and meta-reflection
  prompts live in `pmm/mind/cognition.py` (`SYSTEM2_REFLECTION_PROMPT`,
  `SYSTEM2_META_PROMPT`).
- **Legacy PMM (`KATE_PMM_LEGACY=1`):** Uses `pmm/runtime/prompts.py` (with its
  original event-ID, CTL, and `COMMIT:`/`CLOSE:`/`CLAIM:`/`REFLECT:` protocol) through
  `app/chat/pmm.py` and `pmm/runtime/oneshot_cli.py`. The historical source checksums in
  `pmm/SOURCE_SHA256SUMS` remain preserved for provenance.
