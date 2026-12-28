# vLLM on a Radeon card under Windows

Run on Windows 11 with a Radeon RX 9060 XT (16 GB), WSL2 with Ubuntu 24.04, vLLM 0.19.1 and Qwen3 4B.

1. In Ubuntu: `apt install docker.io`, and AMD's [`rocdxg-roct`](https://github.com/ROCm/librocdxg/releases) 1.2.2, which connects ROCm to the Windows driver.
2. Download a model, for example `Qwen/Qwen3-4B`, to `/root/models/Qwen3-4B`.
3. `bash serve.sh /root/models Qwen3-4B`
4. For Enclave: `ENCLAVE_MODEL_URL=http://127.0.0.1:8000/v1 ENCLAVE_MODELS=Qwen3-4B enclave serve --port 8001`

Two things did not work at first:

- **"Failed to infer device type".** vLLM counts AMD cards with AMD's SMI, which cannot start under WSL, although PyTorch finds the card. [`sitecustomize.py`](sitecustomize.py) gives the few answers vLLM needs. It names an RX 9060 XT; change it for another card.
- **The model's thoughts ended up in the answers.** This vLLM ignored `reasoning_effort: none` for Qwen3. The last line of `serve.sh` turns thinking off in the server.
