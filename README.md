# Modal LLM POC

Proof-of-concept Modal deployments for running large language models on H200 GPUs with OpenAI-compatible endpoints.

Four models are supported, each in its own app file. All endpoints integrate with [oh-my-pi](https://github.com/gbencke/oh-my-pi) via the `openai-completions` provider API.

---

## Models

| File | Model | Backend | Quantization | Size | Context |
|---|---|---|---|---|---|
| `app.py` | [Gemma 4 26B](https://huggingface.co/google/gemma-4-26B-A4B-it) | vLLM 0.19.0 | bf16 | ~52 GB | 128k |
| `app_llamacpp.py` | [DeepSeek R1 70B Distill](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-70B) | llama.cpp | Q4_K_M | ~42.5 GB | 128k |
| `app_llamacpp_gemma3.py` | [Gemma 3 27B](https://huggingface.co/google/gemma-3-27b-it) | llama.cpp | Q4_K_M | ~16.6 GB | 128k |
| `app_llamacpp_qwen3_235b.py` | [Qwen3 235B-A22B](https://huggingface.co/Qwen/Qwen3-235B-A22B) | llama.cpp | Q3_K_M | ~114 GB | 256k |

All apps serve on port 8000 and expose a `/v1` OpenAI-compatible API.

---

## Prerequisites

- [Modal](https://modal.com) account with `modal` CLI configured
- [uv](https://github.com/astral-sh/uv) for dependency management
- Hugging Face token stored as a Modal secret named `huggingface-secret` with key `HF_TOKEN` — required for all four apps
  - Gemma 3 and Gemma 4 are gated; Qwen3 235B and DeepSeek R1 are Apache 2.0 but HuggingFace still requires authentication to pull

Install dependencies:

```bash
uv sync
```

---

## Deployment

Deploy any app with `modal deploy`, then run it to auto-configure oh-my-pi:

```bash
# Gemma 4 26B (vLLM)
modal deploy app.py
modal run app.py

# DeepSeek R1 70B (llama.cpp)
modal deploy app_llamacpp.py
modal run app_llamacpp.py

# Gemma 3 27B (llama.cpp)
modal deploy app_llamacpp_gemma3.py
modal run app_llamacpp_gemma3.py

# Qwen3 235B-A22B (llama.cpp)
modal deploy app_llamacpp_qwen3_235b.py
modal run app_llamacpp_qwen3_235b.py
```

`modal run` resolves the workspace from `~/.modal.toml` and writes the provider entry directly into `~/.pi/agent/models.json` (idempotent). Restart oh-my-pi to pick up the new provider.

---

## Cold Start Behaviour

| App | Strategy | First boot | Subsequent boots |
|---|---|---|---|
| `app.py` | GPU memory snapshot | ~10 min (download + compile + warmup) | ~seconds (snapshot restore + `/wake_up`) |
| `app_llamacpp.py` | No snapshot | ~60 s (GGUF mmap from persistent volume) | ~60 s |
| `app_llamacpp_gemma3.py` | No snapshot | ~60 s (GGUF mmap from persistent volume) | ~60 s |
| `app_llamacpp_qwen3_235b.py` | No snapshot | ~4 min first boot (114 GB download), ~90 s subsequently | ~90 s |

`app.py` uses `enable_memory_snapshot` + `enable_gpu_snapshot`. On first boot it starts vLLM, runs 3 warmup passes to trigger CUDA graph capture, then calls `/sleep` to offload the KV cache before the snapshot is taken. Subsequent boots restore from snapshot and call `/wake_up` to resume serving.

---

## Endpoint URLs

URLs follow the Modal naming pattern `<workspace>--<app-name>-<class>-serve.modal.run/v1`:

| App | Endpoint |
|---|---|
| `app.py` | `https://<workspace>--gemma4-26b-a4b-vllmserver-serve.modal.run/v1` |
| `app_llamacpp.py` | `https://<workspace>--deepseek-r1-70b-llamacpp-llamacppserver-serve.modal.run/v1` |
| `app_llamacpp_gemma3.py` | `https://<workspace>--gemma3-27b-llamacpp-llamacppserver-serve.modal.run/v1` |
| `app_llamacpp_qwen3_235b.py` | `https://<workspace>--qwen3-235b-a22b-llamacpp-llamacppserver-serve.modal.run/v1` |

Replace `<workspace>` with your Modal workspace slug (the active profile name from `~/.modal.toml`).

---

## Manual oh-my-pi Configuration

If you prefer to configure oh-my-pi manually, add provider entries like this:

```yaml
providers:
  modal-gemma4:
    baseUrl: https://<workspace>--gemma4-26b-a4b-vllmserver-serve.modal.run/v1
    api: openai-completions
    auth: none
    models:
      - id: google/gemma-4-26B-A4B-it
        name: Gemma 4 26B bf16 (Modal H200, 128k)
        input: [text]
        contextWindow: 131072
        maxTokens: 8192

  modal-deepseek-r1:
    baseUrl: https://<workspace>--deepseek-r1-70b-llamacpp-llamacppserver-serve.modal.run/v1
    api: openai-completions
    auth: none
    models:
      - id: deepseek-ai/DeepSeek-R1-Distill-Llama-70B
        name: DeepSeek R1 70B Q4_K_M (Modal H200, llama.cpp, 128k)
        input: [text]
        contextWindow: 131072
        maxTokens: 8192

  modal-gemma3:
    baseUrl: https://<workspace>--gemma3-27b-llamacpp-llamacppserver-serve.modal.run/v1
    api: openai-completions
    auth: none
    models:
      - id: google/gemma-3-27b-it
        name: Gemma 3 27B Q4_K_M (Modal H200, llama.cpp, 128k)
        input: [text, image]
        contextWindow: 131072
        maxTokens: 8192

  modal-qwen3-235b:
    baseUrl: https://<workspace>--qwen3-235b-a22b-llamacpp-llamacppserver-serve.modal.run/v1
    api: openai-completions
    auth: none
    models:
      - id: Qwen/Qwen3-235B-A22B-Thinking-2507
        name: Qwen3 235B-A22B Q3_K_M (Modal H200, llama.cpp, 256k)
        input: [text]
        contextWindow: 262144
        maxTokens: 8192
```

---

## Modal Volumes

All apps share persistent volumes to avoid re-downloading weights on every cold start:

| Volume name | Mount path | Used by |
|---|---|---|
| `huggingface-cache` | `/root/.cache/huggingface` | all four apps |
| `vllm-cache` | `/root/.cache/vllm` | `app.py` only |
| `llama-cache` | `/root/.cache/llama` | all three llama.cpp apps |

---

## Notes

### Gemma 4 vLLM patch (`gemma4_tool_parser_patch.py`)

Fixes a streaming tool call bug in vLLM 0.19.0 ([#38909](https://github.com/vllm-project/vllm/issues/38909)): `current_text` was reconstructed from the buffered delta, causing `<|tool_call>` tokens to disappear and be emitted as raw content. The patch is applied at image build time via `.run_commands()`.

### vLLM transformers pin

`app.py` pins `transformers==5.5.0`. vLLM 0.19.0's transitive resolution pulls in transformers 4.52+ which requires `torch.float8_e8m0fnu` (PyTorch 2.7+), absent in the PyTorch bundles shipped with vLLM 0.19.0. Speculative decoding (`gemma4_assistant`) is omitted for the same reason — it requires transformers ≥ 5.6, incompatible with vLLM 0.19.0.

### Gemma 3 tool use template (`gemma3_tool_use.jinja`)

Custom Jinja2 chat template injected into the llama.cpp container to enable tool calling for Gemma 3 27B. The GGUF's embedded template has `supports_tools=false`; this override injects tool definitions and triggers llama.cpp's Generic tool-call handler (JSON grammar-constrained output → `tool_calls`). The `--swa-full` flag enables full sliding window attention for the 128k context.

### DeepSeek R1 reasoning

`app_llamacpp.py` passes `--reasoning-format deepseek` to llama-server, which moves `<think>…</think>` chains of thought into `message.reasoning_content` instead of mixing them into `message.content`.

### Qwen3 235B-A22B (`app_llamacpp_qwen3_235b.py`)

Q4_K_M for a 235B MoE model is 142.65 GB — **it exceeds the H200's 141 GB VRAM budget**. Q3_K_M at ~114 GB is the correct pick.

Context is extended from the native 128k to **256k** using two techniques applied together:

1. **q8_0 KV cache** (`--cache-type-k q8_0 --cache-type-v q8_0`): stores each KV element in 1 byte instead of 2, halving KV memory from ~188 KB/token to ~94 KB/token. Measured perplexity regression on Qwen models is <0.005 — negligible. Requires `--flash-attn on` (already set).
2. **YaRN RoPE scaling** (`--rope-scaling yarn --rope-scale 2.0 --yarn-orig-ctx 131072`): extrapolates positional encodings beyond the 128k training context. `--override-kv qwen3moe.context_length=int:1000000` removes the server-side hard cap at the training length.

**KV cache math (q8_0):** `2 (K+V) × 4 KV heads × 128 head_dim × 1 byte (q8_0) × 94 layers = 94 KB/token`
`27 GB / 94 KB ≈ 287k tokens → 256k fits with headroom.`

The model is split across multiple GGUF shards. `_download_model()` uses `snapshot_download` with an `allow_patterns` filter to fetch only the Q3_K_M shards, then passes the first shard to `llama-server` (which auto-discovers the rest from the same directory). Requires `huggingface-secret` — HuggingFace enforces authentication even for Apache 2.0 repos.

Qwen3 supports **thinking mode** via `<think>…</think>` blocks. `--reasoning-format deepseek` extracts them into `message.reasoning_content`. To skip thinking, prefix the user message with `/no_think`.

### llama.cpp image

All three llama.cpp apps use `ghcr.io/ggml-org/llama.cpp:server-cuda` — the official pre-built image — to avoid a ~30-minute NVCC compilation step. Requires CUDA ≥ 12.9, which Modal H200 satisfies.
