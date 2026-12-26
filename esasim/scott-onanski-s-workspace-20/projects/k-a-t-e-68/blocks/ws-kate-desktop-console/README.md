# KATE Desktop Console

Shows desktop checks, live setup stages and portrait test results. Start one action per click on the selected worker.

An [EsaSim](https://esacode.com/) blueprint block: a view that draws in the browser, in JavaScript (`frontend.js`, `function render(ctx)`).

| | |
|---|---|
| Block | `ws-kate-desktop-console` · version 2 |
| Workspace | Scott ONanski's workspace |
| Author | Scott ONanski |

## Inputs

| Port | Type | Description |
|---|---|---|
| `live` Status | Stream | Optional. |
| `report` Final report | Files (json) | Optional. |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `page` Page | select | `"Desktop"` |  |
| `target` Worker block ID | text | `""` |  |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
