# KATE Ubuntu Setup and Launch

Run Qwen 3.5 4B directly inside this NVIDIA worker job. Check, install and verify without capture. Only Launch starts the desktop, mic and webcam.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-kate-ubuntu-setup-and-launch` · version 7 |
| Workspace | Scott ONanski's workspace |
| Author | Scott ONanski |
| Runs on | NVIDIA GPU |

## Outputs

| Port | Type | Description |
|---|---|---|
| `report` Final report | Files (json) |  |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `mode` Action | select | `"Check"` | Allow 40 GiB for installation. Launch uses the microphone and camera on the desktop worker. |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
