# Modal LLM POC

Proof-of-concept Modal deployments for running large language models on H200 GPUs with OpenAI-compatible endpoints.

Three models are supported, each in its own app file. All endpoints integrate with [oh-my-pi](https://github.com/gbencke/oh-my-pi) via the `openai-completions` provider API.

---

## Models

| File | Model | Backend | Quantization | VRAM |
|---|---|---|---|---|
| `app.py` | [Gemma 4 26B](https://huggingface.co/google/gemma-4-26B-A4B-it) | vLLM 0.19.0 | bf16 | H200 |
| `app_llamacpp.py` | [DeepSeek R1 70B Distill](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-70B) | llama.cpp | Q4_K_M | H200 |
| `app_llamacpp_gemma3.py` | [Gemma 3 27B](https://huggingface.co/google/gemma-3-27b-it) | llama.cpp | Q4_K_M | H200 |

---

## Prerequisites

- [Modal](https://modal.com) account with `modal` CLI configured
- [uv](https://github.com/astral-sh/uv) for dependency management
- Hugging Face token with access to gated models (Gemma 3, Gemma 4) stored as a Modal secret named `huggingface-secret` with key `HF_TOKEN`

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
```

`modal run` writes the provider entry directly into `~/.omp/agent/models.yml`.

---

## Manual oh-my-pi Configuration

If you prefer to configure oh-my-pi manually, add a provider entry like this:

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
```

---

## Notes

### Gemma 4 vLLM patch (`gemma4_tool_parser_patch.py`)

Fixes a streaming tool call bug in vLLM 0.19.0 ([#38909](https://github.com/vllm-project/vllm/issues/38909)): `current_text` was reconstructed from the buffered delta, causing `<|tool_call>` tokens to disappear and be emitted as raw content. The patch is applied at image build time via `.run_commands()`.

### Gemma 3 tool use template (`gemma3_tool_use.jinja`)

Custom Jinja2 chat template injected into the llama.cpp container to enable tool calling for Gemma 3 27B.

### llama.cpp image

Both llama.cpp apps use `ghcr.io/ggml-org/llama.cpp:server-cuda` — the official pre-built image — to avoid a ~30-minute NVCC compilation step. Requires CUDA ≥ 12.9, which Modal H200 satisfies.
