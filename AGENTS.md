<!-- coding-harness:start -->

# Coding harness

A claim that behavior changed needs a command result in `.harness/evidence.jsonl`.
The recorder's exit code is the command's exit code. It does not use a shell, so pipes are not recorded.

```bash
python .harness/record_check.py --ledger .harness/evidence.jsonl --label baseline -- <command>
```

## Commands written in this repo

- test: `not detected`

`not detected` means no command was found in project files. Do not invent a substitute and treat it as proof.
`.harness/evidence.jsonl` is local run output.

<!-- coding-harness:end -->
