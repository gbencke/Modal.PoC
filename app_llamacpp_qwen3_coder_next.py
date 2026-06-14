"""
Modal deployment for Qwen/Qwen3-Coder-Next via llama.cpp.
Uses Q6_K GGUF quantization (~65.5 GB) on an A100 GPU.
Provides an OpenAI-compatible endpoint for use with oh-my-pi.

Why Q6_K over Q8_0?
  Q8_0 is 84.8 GB — exceeds the A100's 80 GB VRAM.
  Q6_K is ~65.5 GB, the highest quality quantization that fits.

Context budget on A100 (80 GB) with one decode slot:
  model Q6_K         : ~65.5 GB
  KV cache f16 256k  : 1 × 262144 tokens × ~24 KB/token ≈ 6.4 GB
  total              : ~72 GB — comfortably within 80 GB

  KV size derivation (f16 = 2 bytes per element):
    2 (K+V) × 2 KV heads × 256 head_dim × 2 bytes (f16) × 12 attention layers
    = 24,576 bytes ≈ 24 KB per token

  Why f16 KV (not q8_0)?
    Only 12 of the 48 layers are Gated Attention layers that use a standard KV cache.
    The remaining 36 are DeltaNet (linear attention) — no KV cache overhead.
    This makes the total KV footprint tiny (~6.4 GB for 256k), so full-precision
    f16 KV fits with no quality loss from quantization.

Native 256k context:
  Qwen3-Coder-Next was trained natively on 262,144 tokens — no YaRN RoPE scaling
  is needed. This contrasts with Qwen3-235B which required YaRN to reach 256k.
  (To extend beyond 256k to 1M, use --rope-scaling yarn --rope-scale 4
  --yarn-orig-ctx 262144, but that is not needed here.)

Model architecture:
  Hybrid MoE: 48 layers in pattern 12 × (3 × DeltaNet → 1 × Gated Attention).
  Gated Attention: 16 Q heads, 2 KV heads, 256 head-dim.
  DeltaNet: 32 V heads, 16 QK heads, 128 head-dim (linear attention, no KV cache).
  MoE: 512 total experts, 10 activated per token, 1 shared expert.

The model is Apache 2.0 licensed.

Deployment
----------
    modal deploy app_llamacpp_qwen3_coder_next.py    # deploy, print endpoint URL
    modal run app_llamacpp_qwen3_coder_next.py       # configure oh-my-pi after deploy

Manual oh-my-pi config (providers entry written by `modal run`):

    providers:
      modal-qwen3-coder-next:
        baseUrl: https://<workspace>--qwen3-coder-next-llamacpp-llamacppserver-serve.modal.run/v1
        api: openai-completions
        auth: none
        models:
          - id: Qwen/Qwen3-Coder-Next
            name: Qwen3 Coder Next Q6_K (Modal A100, llama.cpp, 256k)
            input: [text]
            contextWindow: 262144
            maxTokens: 8192

Thinking mode
-------------
Qwen3-Coder-Next supports two modes controlled by the chat template:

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

MODEL_REPO   = "Qwen/Qwen3-Coder-Next-GGUF"
MODEL_QUANT  = "Q6_K"
MODEL_SUBDIR = "Qwen3-Coder-Next-Q6_K"
MODEL_NAME  = "Qwen/Qwen3-Coder-Next"
LLAMA_PORT  = 8000
MINUTES     = 60  # seconds

# llama-server binary inside ghcr.io/ggml-org/llama.cpp:server-cuda
LLAMA_BIN   = "/app/llama-server"

PI_MODELS_JSON = os.path.expanduser("~/.pi/agent/models.json")

# ---------------------------------------------------------------------------
# Container image
# ---------------------------------------------------------------------------
#
# ghcr.io/ggml-org/llama.cpp:server-cuda is the official pre-built image.
# Using this avoids building llama.cpp from source (~30 min with NVCC).

llama_image = (
    modal.Image.from_registry(
        "ghcr.io/ggml-org/llama.cpp:server-cuda",
        add_python="3.12",  # image has no Python; add for model download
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

app = modal.App("qwen3-coder-next-llamacpp")

# GGUF weights — persisted so first-boot download (~65.5 GB) is not repeated.
hf_vol    = modal.Volume.from_name("huggingface-cache", create_if_missing=True)

# llama.cpp runtime artifacts — persisted across container restarts.
llama_vol = modal.Volume.from_name("llama-cache", create_if_missing=True)

# ---------------------------------------------------------------------------
# Pre-download function  (run once before first web request)
#
#   modal run app_llamacpp_qwen3_coder_next.py::download_model
#
# Runs in a CPU-only container with no request timeout. Writes shards into
# hf_vol so that LlamaCppServer.start() just mmaps cached files (~60 s).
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
    """Download Q6_K shards into the persistent HuggingFace volume.

    Run once (or whenever you want to refresh the cache):

        modal run app_llamacpp_qwen3_coder_next.py::download_model

    Subsequent LlamaCppServer cold starts will mmap from volume (~60 s).
    """
    import os
    import time
    from huggingface_hub import snapshot_download

    print(f"Downloading Q6_K GGUFs from {MODEL_REPO} ...")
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
    """Pipe subprocess stdout and stderr to container logs via background threads."""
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
# Helper: download GGUF shards
# ---------------------------------------------------------------------------

def _download_model() -> str:
    """Download all Q6_K GGUF shards and return the path to the first shard.

    The official Qwen GGUF repo stores shards at the repository root (no
    subdirectory), e.g.:
      Qwen3-Coder-Next-Q6_K-00001-of-00003.gguf
      ...

    llama-server accepts the first shard and auto-discovers the rest from
    the same directory.

    Returns the absolute path to the first shard (lowest sort order).
    """
    from huggingface_hub import snapshot_download

    _log(f"Downloading Q6_K shards from {MODEL_REPO}...")
    t0 = time.monotonic()
    local_dir = snapshot_download(
        repo_id=MODEL_REPO,
        allow_patterns=[f"{MODEL_SUBDIR}/*.gguf"],
        cache_dir="/root/.cache/huggingface",
        token=os.environ.get("HF_TOKEN"),
    )
    elapsed = time.monotonic() - t0
    _log(f"Snapshot downloaded to {local_dir} ({elapsed:.1f}s)")

    shards = sorted(glob.glob(
        os.path.join(local_dir, MODEL_SUBDIR, "*.gguf"), recursive=False
    ))

    if not shards:
        raise FileNotFoundError(
            f"No GGUF files found in {local_dir}/{MODEL_SUBDIR}/"
        )

    _log(f"Found {len(shards)} Q6_K shard(s):")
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

    CTX_SIZE — context window (default 262144 = 256k, native for this model).

    No YaRN RoPE flags are needed: Qwen3-Coder-Next's training context is
    262144 tokens, so --ctx-size 262144 is within the model's native range.

    Memory budget on A100 (80 GB) with one decode slot:
      model Q6_K         : ~65.5 GB
      KV cache f16 256k  : ~6.4 GB
      total              : ~72 GB — 8 GB headroom within 80 GB A100

    KV size per token (f16) = 2 (K+V) × 2 (KV heads) × 256 (head_dim)
                              × 2 bytes (f16) × 12 (attention layers)
                            = 24,576 bytes ≈ 24 KB

    Flash attention is recommended for large context inference.
    """
    ctx_size = os.environ.get("CTX_SIZE", "262144")

    return [
        LLAMA_BIN,
        "--model",    model_path,
        "--alias",    MODEL_NAME,           # served model name in /v1/models
        "--host",     "0.0.0.0",
        "--port",     str(LLAMA_PORT),
        "--ctx-size", ctx_size,
        "--n-gpu-layers", "all",            # offload all layers to GPU
        "--flash-attn", "on",               # recommended for large context
        "--cache-type-k", "f16",            # full-precision K cache (fits in A100)
        "--cache-type-v", "f16",            # full-precision V cache (fits in A100)
        "--parallel", "1",                  # single decode slot — full 256k KV available
        "--cont-batching",                  # continuous batching
        "--cache-prompt",                   # KV prompt caching for repeated prefixes
        "--jinja",                          # Jinja chat template from GGUF metadata
        # Qwen3-Coder-Next emits <think>…</think> chains of thought.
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
    KV cache + building CUDA graphs). Timeout is 20 min to allow for the
    first-boot GGUF download. 503s are logged at a reduced rate to avoid noise.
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
    gpu="A100-80GB:1",
    scaledown_window=20 * MINUTES,
    timeout=20 * MINUTES,  # headroom: 65.5 GB download + CUDA graph init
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
        """Download Q6_K GGUF shards (cached after first boot), start
        llama-server, wait for /health, then run 3 warmup passes.

        llama.cpp has no sleep/wake API so Modal GPU snapshots are not used.
        Cold starts are ~2 min on first boot (65.5 GB download) and ~60 s
        on subsequent boots (GGUF memory-mapped from persistent volume +
        CUDA graph init for 256k context).

        Requires the 'huggingface-secret' Modal secret with HF_TOKEN set.
        """
        import urllib.request

        _banner("CONTAINER START — start()")
        _log(f"Model repo : {MODEL_REPO}")
        _log(f"Quantized  : Q6_K (~65.5 GB)")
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

    Run after `modal deploy app_llamacpp_qwen3_coder_next.py`:

        modal run app_llamacpp_qwen3_coder_next.py

    Derives the workspace slug from ~/.modal.toml and upserts the
    modal-qwen3-coder-next provider entry (idempotent).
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
                "--qwen3-coder-next-llamacpp-llamacppserver-serve.modal.run/v1"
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
            "--qwen3-coder-next-llamacpp-llamacppserver-serve.modal.run/v1"
        )
        print(
            f"\n[WARN] Could not resolve URL automatically.\n"
            f"       Placeholder written — replace <workspace> manually.\n"
            f"       Run `modal deploy app_llamacpp_qwen3_coder_next.py` first.",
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
    action = "Updated" if "modal-qwen3-coder-next" in providers else "Added"

    providers["modal-qwen3-coder-next"] = {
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

    print(f"\n{action} provider 'modal-qwen3-coder-next' in {models_path}")
    print(f"  baseUrl  : {base_url}")
    print(f"  model id : {MODEL_NAME}")
    print(f"  quant    : Q6_K (~65.5 GB)")
    print(f"  context  : 262144 tokens (256k, native — no YaRN needed)")
    print()
    print("Restart .pi to pick up the new provider.")
    print("=" * 60)
