# KATE Ubuntu Setup and Launch

Check this desktop, install an isolated copy, or launch K.A.T.E. with local memory.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-kate-ubuntu-setup-and-launch` · version 1 |
| Workspace | Scott ONanski's workspace |
| Author | Scott ONanski |
| Runs on | Any worker |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `mode` Action | select | `"Check"` | Check first. Install downloads a separate copy and models (20 GiB free). Verify tests CUDA and assets. Launch opens a desktop window with microphone and webcam enabled, using a separate local memory. Close it to finish. Run the worker in a desktop terminal. |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
