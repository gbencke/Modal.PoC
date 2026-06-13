"""
Modal deployment for Qwen/Qwen3-235B-A22B via llama.cpp.
Uses bartowski's Q3_K_M GGUF quantization (~114 GB) on an H200 GPU.
Provides an OpenAI-compatible endpoint for use with oh-my-pi.

Why Q3_K_M over Q4_K_M?
  Q4_K_M is 142.65 GB — it exceeds the H200's 141 GB VRAM budget.
  Q3_K_M is ~114 GB. With q8_0 KV cache this leaves ~39 GB for KV,
  enabling 256k context (YaRN-extended) instead of the native 128k.

Context budget on H200 (141 GB) with one decode slot:
  model Q3_K_M     : ~114 GB
  KV cache q8_0    : 1 × 262144 tokens × ~94 KB/token ≈ 24 GB
  total            : ~138 GB — comfortably within 141 GB

  KV size derivation (q8_0 = 1 byte per element vs 2 bytes for f16):
    2 (K+V) × 4 KV heads × 128 head_dim × 1 byte (q8_0) × 94 layers
    = 96,256 bytes ≈ 94 KB per token

  Why not f16 KV at 256k?
    256k × 188 KB/token ≈ 47 GB — exceeds the ~27 GB budget on H200.
    q8_0 cuts that to ~24 GB, fitting cleanly within the same budget
    as 128k f16 was before. Measured perplexity regression on Qwen
    models is <0.005 — negligible in practice.

YaRN context extension:
  The model's native training context is 131072 (128k). YaRN RoPE
  scaling extrapolates beyond that by rescaling positional frequencies.
  rope-scale = target_ctx / native_ctx = 262144 / 131072 = 2.0
  --override-kv unlocks llama-server's hard cap at the training length.

The model is not gated — no HF token required (Apache 2.0).

Deployment
----------
    modal deploy app_llamacpp_qwen3_235b.py    # pull image, deploy, print endpoint URL
    modal run app_llamacpp_qwen3_235b.py       # configure oh-my-pi after deploy

Manual oh-my-pi config (providers entry written by `modal run`):

    providers:
      modal-qwen3-235b:
        baseUrl: https://<workspace>--qwen3-235b-a22b-llamacpp-llamacppserver-serve.modal.run/v1
        api: openai-completions
        auth: none
        models:
          - id: Qwen/Qwen3-235B-A22B
            name: Qwen3 235B-A22B Q3_K_M (Modal H200, llama.cpp, 256k)
            input: [text]
            contextWindow: 262144
            maxTokens: 8192

Thinking mode
-------------
Qwen3 supports two modes controlled by the chat template:

  Thinking on  (default): the model reasons internally via <think>…</think>
    blocks before answering. These are extracted into reasoning_content by
    --reasoning-format deepseek.

  Thinking off: prefix the user message with /no_think or add a system
    prompt that starts with /no_think to skip the reasoning step.
"""

import glob
import os
import subprocess
import threading
import time

import modal

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL_REPO   = "bartowski/Qwen_Qwen3-235B-A22B-Thinking-2507-GGUF"
MODEL_QUANT  = "Q3_K_M"
# bartowski organises GGUFs in subdirectories named <model>-<quant>/
MODEL_SUBDIR = "Qwen_Qwen3-235B-A22B-Thinking-2507-Q3_K_M"
MODEL_NAME   = "Qwen/Qwen3-235B-A22B-Thinking-2507"  # alias in /v1/models
LLAMA_PORT   = 8000
MINUTES      = 60  # seconds

# llama-server binary inside ghcr.io/ggml-org/llama.cpp:server-cuda
LLAMA_BIN    = "/app/llama-server"

PI_MODELS_JSON = os.path.expanduser("~/.pi/agent/models.json")

# ---------------------------------------------------------------------------
# Container image
# ---------------------------------------------------------------------------
#
# ghcr.io/ggml-org/llama.cpp:server-cuda is the official pre-built image.
# It contains only the llama-server binary and its runtime dependencies.
# As of mid-2026 it requires CUDA >= 12.9 — Modal H200 runs CUDA 12.9. ✓
#
# Using this image avoids building llama.cpp from source (~30 min with NVCC);
# image pull from GHCR takes seconds and the result is cached by Modal.

llama_image = (
    modal.Image.from_registry(
        "ghcr.io/ggml-org/llama.cpp:server-cuda",
        add_python="3.12",  # image has no Python; add it for model download
    )
    .entrypoint([])  # clear default llama-server entrypoint; we manage startup
    .uv_pip_install(
        "huggingface-hub[hf_xet]>=0.36",  # model download + fast Xet protocol
    )
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",  # faster HF downloads via Xet protocol
        }
    )
)

# ---------------------------------------------------------------------------
# Modal app + volumes
# ---------------------------------------------------------------------------

app = modal.App("qwen3-235b-a22b-llamacpp")

# GGUF weights — persisted so first-boot download (~114 GB) is not repeated.
hf_vol    = modal.Volume.from_name("huggingface-cache", create_if_missing=True)

# llama.cpp runtime artifacts — persisted across container restarts.
llama_vol = modal.Volume.from_name("llama-cache", create_if_missing=True)

# ---------------------------------------------------------------------------
# Pre-download function  (run once before first web request)
#
#   modal run app_llamacpp_qwen3_235b.py::download_model
#
# Runs in a CPU-only container with no request timeout. Writes shards into
# hf_vol so that LlamaCppServer.start() just mmaps cached files (~90 s).
# ---------------------------------------------------------------------------

_download_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("huggingface-hub[hf_xet]>=0.36")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)


@app.function(
    image=_download_image,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/root/.cache/huggingface": hf_vol},
    timeout=60 * MINUTES,
    cpu=4,
)
def download_model() -> None:
    """Download Q3_K_M shards into the persistent HuggingFace volume.

    Run once (or whenever you want to refresh the cache):

        modal run app_llamacpp_qwen3_235b.py::download_model

    Subsequent LlamaCppServer cold starts will mmap from volume (~90 s).
    """
    import os
    import time
    from huggingface_hub import snapshot_download

    print(f"Downloading {MODEL_SUBDIR} from {MODEL_REPO} ...")
    t0 = time.monotonic()
    local_dir = snapshot_download(
        repo_id=MODEL_REPO,
        allow_patterns=[f"{MODEL_SUBDIR}/*.gguf"],
        cache_dir="/root/.cache/huggingface",
        token=os.environ.get("HF_TOKEN"),
    )
    elapsed = time.monotonic() - t0
    print(f"Done in {elapsed:.1f}s  →  {local_dir}")
    hf_vol.commit()


# ---------------------------------------------------------------------------
# Verbose logging helpers (run inside the container)
# ---------------------------------------------------------------------------

def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _log(msg: str) -> None:
    """Print a timestamped log line to container stdout (captured by Modal)."""
    print(f"[{_ts()}] {msg}", flush=True)


def _banner(title: str) -> None:
    bar = "=" * 60
    _log(bar)
    _log(f"  {title}")
    _log(bar)


def _stream_subprocess_output(proc: subprocess.Popen, tag: str = "llama") -> None:
    """Pipe subprocess stdout and stderr to container logs via background threads.

    Each line is prefixed with a timestamp and stream tag so it is easy to
    correlate with the health-check and warmup phases logged from Python.
    """
    def _pipe(stream, prefix: str) -> None:
        for raw in iter(stream.readline, b""):
            line = raw.decode(errors="replace").rstrip("\n")
            if line:
                print(f"[{_ts()}][{prefix}] {line}", flush=True)

    threading.Thread(
        target=_pipe, args=(proc.stdout, f"{tag}:stdout"), daemon=True
    ).start()
    threading.Thread(
        target=_pipe, args=(proc.stderr, f"{tag}:stderr"), daemon=True
    ).start()


# ---------------------------------------------------------------------------
# Helper: download split GGUF shards
# ---------------------------------------------------------------------------

def _download_model() -> str:
    """Download all Q3_K_M GGUF shards and return the path to the first shard.

    bartowski organises GGUFs inside per-quant subdirectories, e.g.:
      Qwen_Qwen3-235B-A22B-Thinking-2507-Q3_K_M/
        Qwen_Qwen3-235B-A22B-Thinking-2507-Q3_K_M-00001-of-00005.gguf
        ...

    snapshot_download fetches only that subdirectory. llama-server accepts
    the first shard and auto-discovers the rest from the same directory.

    Returns the absolute path to the first shard (lowest sort order).
    """
    from huggingface_hub import snapshot_download

    _log(f"Downloading {MODEL_SUBDIR} shards from {MODEL_REPO}...")
    t0 = time.monotonic()
    local_dir = snapshot_download(
        repo_id=MODEL_REPO,
        allow_patterns=[f"{MODEL_SUBDIR}/*.gguf"],
        cache_dir="/root/.cache/huggingface",
        token=os.environ.get("HF_TOKEN"),
    )
    elapsed = time.monotonic() - t0
    _log(f"Snapshot downloaded to {local_dir} ({elapsed:.1f}s)")

    # shards are inside the subdirectory
    shards = sorted(glob.glob(
        os.path.join(local_dir, MODEL_SUBDIR, "*.gguf"), recursive=False
    ))
    if not shards:
        raise FileNotFoundError(
            f"No GGUF files found in {local_dir}/{MODEL_SUBDIR}/"
        )

    _log(f"Found {len(shards)} shard(s):")
    for s in shards:
        size_gb = os.path.getsize(s) / 1024**3
        _log(f"  {os.path.basename(s)}  ({size_gb:.1f} GB)")

    first_shard = shards[0]
    _log(f"First shard (passed to llama-server): {first_shard}")
    return first_shard


# ---------------------------------------------------------------------------
# Helper: build llama-server command
# ---------------------------------------------------------------------------

def _llama_cmd(*, model_path: str) -> list[str]:
    """Return the llama-server argv list.

    CTX_SIZE — context window (default 262144 = 256k via YaRN).

    Memory budget on H200 (141 GB) with one decode slot:
      model Q3_K_M    : ~114 GB
      KV cache q8_0   : 1 × 262144 tokens × 94 KB/token  ≈ 24 GB
      total           : ~138 GB — comfortable within 141 GB

    KV size per token (q8_0) = 2 (K+V) × 4 KV heads × 128 head_dim × 1 byte × 94 layers
                             = 96,256 bytes ≈ 94 KB

    YaRN RoPE scaling extends the native 128k training context to 256k.
      rope-scale = 262144 / 131072 = 2.0
      --override-kv removes the hard server-side cap at the training length.

    Flash attention is required when using quantized KV cache types.
    """
    ctx_size = os.environ.get("CTX_SIZE", "262144")

    return [
        LLAMA_BIN,
        "--model",    model_path,
        "--alias",    MODEL_NAME,       # served model name in /v1/models
        "--host",     "0.0.0.0",
        "--port",     str(LLAMA_PORT),
        "--ctx-size", ctx_size,
        "--n-gpu-layers", "all",        # offload all layers to GPU
        "--flash-attn", "on",           # required for quantized KV cache
        "--cache-type-k", "q8_0",       # quantize K cache: 1 byte/elem vs 2 for f16
        "--cache-type-v", "q8_0",       # quantize V cache: halves total KV memory
        "--rope-scaling", "yarn",       # YaRN RoPE — extrapolates beyond training ctx
        "--rope-scale",   "2.0",        # 262144 / 131072 = 2.0
        "--yarn-orig-ctx", "131072",    # model's native training context length
        # Unlock the server-side cap that clamps ctx to the training length.
        # Key must match the GGUF model architecture name (qwen3moe for this MoE).
        "--override-kv", "qwen3moe.context_length=int:1000000",
        "--parallel", "1",              # single decode slot — full 256k KV available
        "--cont-batching",              # continuous batching
        "--cache-prompt",               # KV prompt caching for repeated prefixes
        "--jinja",                      # Jinja chat template from GGUF metadata
        # Qwen3 emits <think>…</think> chains of thought.
        # "deepseek" format moves them to message.reasoning_content so they
        # are not mixed into message.content seen by oh-my-pi.
        "--reasoning-format", "deepseek",
        "--log-timestamps",
        "--verbose",
    ]


# ---------------------------------------------------------------------------
# Helper: wait for llama-server /health
# ---------------------------------------------------------------------------

def _wait_for_llama(timeout: int = 1200) -> None:
    """Poll /health until llama-server returns 200.

    llama-server returns 503 while in SERVER_STATE_LOADING_MODEL (allocating
    KV cache + building CUDA graphs). For a 235B model this loading phase can
    take several minutes; we log 503 at a reduced rate to avoid noise.
    Timeout is 20 min to allow for the first-boot GGUF download.
    """
    import urllib.error
    import urllib.request

    url = f"http://127.0.0.1:{LLAMA_PORT}/health"
    deadline = time.monotonic() + timeout
    attempt = 0
    last_503_log = 0.0
    while time.monotonic() < deadline:
        attempt += 1
        try:
            with urllib.request.urlopen(url, timeout=5):
                _log(f"llama-server /health OK after {attempt} poll(s)")
                return
        except urllib.error.HTTPError as exc:
            if exc.code == 503:
                # Server is alive but still loading — log every 30 s to avoid noise
                now = time.monotonic()
                if now - last_503_log >= 30:
                    elapsed = now - (deadline - timeout)
                    _log(f"  /health poll #{attempt:>3d}: 503 loading ({elapsed:.0f}s elapsed) …")
                    last_503_log = now
            else:
                _log(f"  /health poll #{attempt:>3d}: HTTP {exc.code} — {exc!s}")
        except (urllib.error.URLError, OSError) as exc:
            _log(f"  /health poll #{attempt:>3d}: not ready — {exc!s}")
        time.sleep(2)
    raise TimeoutError(
        f"llama-server did not become healthy within {timeout}s ({attempt} polls)"
    )


# ---------------------------------------------------------------------------
# LlamaCppServer class
# ---------------------------------------------------------------------------

@app.cls(
    image=llama_image,
    gpu="H200:1",
    scaledown_window=20 * MINUTES,
    timeout=20 * MINUTES,  # extra headroom: 114 GB download + CUDA graph init
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={
        "/root/.cache/huggingface": hf_vol,
        "/root/.cache/llama":       llama_vol,
    },
)
@modal.concurrent(max_inputs=32)
class LlamaCppServer:

    @modal.enter()
    def start(self) -> None:
        """Download Q3_K_M GGUF shards (cached after first boot), start
        llama-server, wait for /health, then run 3 warmup passes.

        llama.cpp has no sleep/wake API so Modal GPU snapshots are not used.
        Cold starts are ~2–4 min on first boot (114 GB download) and ~90 s
        on subsequent boots (GGUF memory-mapped from persistent volume +
        CUDA graph init for 256k context).

        Requires the 'huggingface-secret' Modal secret with HF_TOKEN set.
        HuggingFace requires authentication even for Apache 2.0 repos.
        """
        import urllib.request

        _banner("CONTAINER START — start()")
        _log(f"Model repo : {MODEL_REPO}")
        _log(f"Quantized  : {MODEL_SUBDIR} (~114 GB, split shards)")
        _log(f"Served as  : {MODEL_NAME}")
        _log(f"CTX_SIZE   : {os.environ.get('CTX_SIZE', '262144 (default)')}")
        _log(f"HF_TOKEN   : {'set' if os.environ.get('HF_TOKEN') else 'NOT SET (will fail)'}")
        _log(f"llama-server binary: {LLAMA_BIN}")

        model_path = _download_model()

        cmd = _llama_cmd(model_path=model_path)
        _log("llama-server command:")
        for i in range(0, len(cmd), 4):
            _log("  " + " ".join(cmd[i : i + 4]))

        t0 = time.monotonic()
        _log("Launching llama-server subprocess...")
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        _log(f"llama-server started (pid={self._proc.pid})")
        _stream_subprocess_output(self._proc, tag="llama")

        _log("Waiting for llama-server /health endpoint...")
        _wait_for_llama(timeout=1200)
        _log(f"llama-server serving — startup took {time.monotonic() - t0:.1f}s")

        _log("Running 3 warmup passes to prime CUDA kernels...")
        for i in range(1, 4):
            tp = time.monotonic()
            body = (
                b'{"model":"' + MODEL_NAME.encode() + b'",'
                b'"messages":[{"role":"user","content":"warmup"}],'
                b'"max_tokens":1}'
            )
            req = urllib.request.Request(
                f"http://127.0.0.1:{LLAMA_PORT}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    status = resp.status
            except Exception as exc:
                status = f"ERROR: {exc!r}"
            _log(f"  warmup pass {i}/3: HTTP {status} ({time.monotonic() - tp:.2f}s)")

        _banner(f"start() COMPLETE — {time.monotonic() - t0:.1f}s total")

    @modal.web_server(port=LLAMA_PORT, startup_timeout=20 * MINUTES)
    def serve(self) -> None:
        """Expose llama-server's HTTP port as a Modal web endpoint.

        The llama-server subprocess started in start() already owns port 8000.
        This method body is a no-op — Modal's web_server decorator wires the
        container port to the public HTTPS URL automatically.
        """


# ---------------------------------------------------------------------------
# Local entrypoint: auto-configure oh-my-pi after deploy
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def configure_pi() -> None:
    """Resolve the deployed endpoint URL and patch ~/.pi/agent/models.json.

    Run after `modal deploy app_llamacpp_qwen3_235b.py`:

        modal run app_llamacpp_qwen3_235b.py

    Derives the workspace slug from ~/.modal.toml and upserts the
    modal-qwen3-235b provider entry (idempotent).
    """
    import json
    import pathlib
    import sys

    print("=" * 60)
    print("  configure_pi — patching ~/.pi/agent/models.json")
    print("=" * 60)

    base_url: str | None = None

    print("\nResolving deployed URL from ~/.modal.toml...")
    try:
        import tomllib

        modal_cfg = pathlib.Path.home() / ".modal.toml"
        with modal_cfg.open("rb") as f:
            cfg = tomllib.load(f)

        profile = os.environ.get("MODAL_PROFILE")
        if not profile:
            for name, section in cfg.items():
                if isinstance(section, dict) and section.get("active"):
                    profile = name
                    break
        if not profile:
            profile = "default"

        profile_data = cfg.get(profile, {})
        workspace = (
            profile_data.get("workspace_username")
            or profile_data.get("username")
            or (profile if profile != "default" else None)
        )
        if workspace:
            base_url = (
                f"https://{workspace}"
                "--qwen3-235b-a22b-llamacpp-llamacppserver-serve.modal.run/v1"
            )
            print(f"  workspace : {workspace!r}")
            print(f"  URL       : {base_url}")
        else:
            print("  Could not determine workspace from profile")
    except Exception as exc:
        print(f"  Could not read ~/.modal.toml: {exc}")

    if not base_url:
        base_url = (
            "https://<workspace>"
            "--qwen3-235b-a22b-llamacpp-llamacppserver-serve.modal.run/v1"
        )
        print(
            f"\n[WARN] Could not resolve URL automatically.\n"
            f"       Placeholder written — replace <workspace> manually.\n"
            f"       Run `modal deploy app_llamacpp_qwen3_235b.py` first if you haven't already.",
            file=sys.stderr,
        )

    models_path = pathlib.Path(PI_MODELS_JSON)
    if not models_path.exists():
        print(
            f"\n[ERROR] {models_path} not found — is .pi installed?",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"\nLoading {models_path}...")
    with models_path.open() as f:
        data = json.load(f)

    providers = data.setdefault("providers", {})
    action = "Updated" if "modal-qwen3-235b" in providers else "Added"

    providers["modal-qwen3-235b"] = {
        "baseUrl": base_url,
        "api": "openai-completions",
        "apiKey": "not-needed",
        "models": [
            {"id": MODEL_NAME, "contextWindow": 262144, "maxTokens": 8192},
        ],
    }

    with models_path.open("w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")

    print(f"\n{action} provider 'modal-qwen3-235b' in {models_path}")
    print(f"  baseUrl  : {base_url}")
    print(f"  model id : {MODEL_NAME}")
    print(f"  quant    : Q3_K_M (~114 GB, split shards, thinking variant)")
    print(f"  context  : 262144 tokens (256k via YaRN, q8_0 KV cache)")
    print()
    print("Restart .pi to pick up the new provider.")
    print("=" * 60)
