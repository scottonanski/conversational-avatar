# Kate's PMM: provenance

This directory is Kate's own, independent copy of the Persistent Mind Model runtime. K.A.T.E. runs
it in the avatar's Python environment (`float-eval/ff`) from `live/pmm.py`. It does not import,
execute or read anything from the standalone PMM repository. Changes here do not affect the
original PMM research, and changes there do not affect Kate.

## Source

- Copied 2026-12-06 from `/home/scott/Development/persistent-mind-model-v1.0/pmm/`, taken as
  the working tree Kate was running at the time.
- Base commit `b36fd0ae5f51459277fc9397e93b2e4ccdd81491`, plus the working-tree changes present
  then. The three files that differ from that commit are `pmm/adapters/ollama_adapter.py` and
  `pmm/runtime/oneshot_cli.py` (spoken mode) and `pmm/tests/test_generation_results.py`.
- All 167 `.py` files of the `pmm` package were copied unchanged, tests included. Their
  checksums at copy time are in `SOURCE_SHA256SUMS`; from this directory, run
  `sha256sum -c SOURCE_SHA256SUMS`.
- `LICENSE.md` is the PMM license, copied from the same repository.
- Not copied: the standalone repository's apps, docs, experiments and scripts, its `.env` and
  `.venv`, and any ledger.
- The standalone repository was not modified. Its `git status` was the same before and after.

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
  verified afterwards (183 events, 0 breaks). Record:
  `efficiency-research/runs/K1-kate-own-pmm/`.
- Module footprint of one turn: 64 `pmm` modules, `networkx` the only third-party import, and
  0.28 s for import plus the turn with the LLM stubbed
  (`efficiency-research/pmm-boundary/BOUNDARY.md`).

## Cognitive instructions

Kate's prompts still come from `pmm/runtime/prompts.py`, unchanged from the original PMM.
Rewriting them for Kate is deliberate future work that Scott will lead. See
`efficiency-research/pmm-boundary/BOUNDARY.md` §3 for what is runtime protocol and what is
experimental conditioning.
