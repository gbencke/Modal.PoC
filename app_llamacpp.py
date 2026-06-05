"""
Modal deployment for deepseek-ai/DeepSeek-R1-Distill-Llama-70B via llama.cpp.
Uses bartowski's Q4_K_M GGUF quantization (~42.5 GB) on an H200 GPU.
Provides an OpenAI-compatible endpoint for use with oh-my-pi.

The container image is pulled directly from the official llama.cpp GHCR registry
(ghcr.io/ggml-org/llama.cpp:server-cuda) — no compilation required. The image
requires CUDA >= 12.9, which Modal H200 satisfies.

Deployment
----------
    modal deploy app_llamacpp.py    # pull image, deploy, print endpoint URL
    modal run app_llamacpp.py       # configure oh-my-pi after deploy

Manual oh-my-pi config (providers entry written by `modal run app_llamacpp.py`):

    providers:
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
"""

import os
import subprocess
import threading
import time

import modal

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL_REPO = "bartowski/DeepSeek-R1-Distill-Llama-70B-GGUF"
MODEL_FILE = "DeepSeek-R1-Distill-Llama-70B-Q4_K_M.gguf"  # ~42.5 GB, single file
MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Llama-70B"  # alias in /v1/models
LLAMA_PORT = 8000
MINUTES    = 60  # seconds

# llama-server binary path inside ghcr.io/ggml-org/llama.cpp:server-cuda
LLAMA_BIN  = "/app/llama-server"

OMP_MODELS_YML = os.path.expanduser("~/.omp/agent/models.yml")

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
    .entrypoint([])  # clear the default llama-server entrypoint; we manage startup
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

app = modal.App("deepseek-r1-70b-llamacpp")

# GGUF weights — persisted so first-boot download (~42.5 GB) is not repeated.
hf_vol    = modal.Volume.from_name("huggingface-cache", create_if_missing=True)

# llama.cpp runtime artifacts (slot KV caches, etc.) — persisted across restarts.
llama_vol = modal.Volume.from_name("llama-cache", create_if_missing=True)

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
# Helper: build llama-server command
# ---------------------------------------------------------------------------

def _llama_cmd(*, model_path: str) -> list[str]:
    """Return the llama-server argv list.

    CTX_SIZE — context window (default 131072 = 128k). DeepSeek-R1-Distill
               was trained with 128k context via YaRN RoPE scaling; llama.cpp
               reads the scaling parameters from GGUF metadata automatically.

    Memory budget on H200 (141 GB) with a single decode slot:
      model Q4_K_M  : ~43 GB
      KV cache f16  : 1 × 131072 tokens × ~320 KB/token ≈ 40 GB
      total         : ~83 GB — comfortable within 141 GB
    """
    ctx_size = os.environ.get("CTX_SIZE", "131072")

    return [
        LLAMA_BIN,
        "--model",    model_path,
        "--alias",    MODEL_NAME,       # served model name in /v1/models
        "--host",     "0.0.0.0",
        "--port",     str(LLAMA_PORT),
        "--ctx-size", ctx_size,
        "--n-gpu-layers", "all",        # offload all layers to GPU
        "--flash-attn", "on",           # FlashAttention — must pass value explicitly;
                                        # bare --flash-attn consumes the next arg as value
        "--parallel", "1",              # single decode slot — full 128k available
        "--cont-batching",              # continuous batching
        "--cache-prompt",               # KV prompt caching for repeated prefixes
        "--jinja",                      # Jinja chat template from GGUF metadata
        # DeepSeek-R1 emits <think>…</think> chains of thought.
        # "deepseek" format moves them to message.reasoning_content so they
        # are not mixed into message.content seen by oh-my-pi.
        "--reasoning-format", "deepseek",
        "--log-timestamps",
        "--verbose",
    ]


# ---------------------------------------------------------------------------
# Helper: wait for llama-server /health
# ---------------------------------------------------------------------------

def _wait_for_llama(timeout: int = 900) -> None:
    """Poll /health until llama-server returns 200.

    llama-server returns 503 while it is in SERVER_STATE_LOADING_MODEL
    (allocating KV cache + building CUDA graphs for 128k context).
    For a 70B model this loading phase can take several minutes, so we
    log 503 at a lower rate and distinguish it from connection refused.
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
    timeout=10 * MINUTES,
    volumes={
        "/root/.cache/huggingface": hf_vol,
        "/root/.cache/llama":       llama_vol,
    },
)
@modal.concurrent(max_inputs=32)
class LlamaCppServer:

    @modal.enter()
    def start(self) -> None:
        """Download GGUF model (cached after first boot), start llama-server,
        wait for /health, then run 3 warmup passes to prime CUDA kernels.

        llama.cpp has no sleep/wake API so Modal GPU snapshots are not used.
        Cold starts are fast (~60 s): 42.5 GB GGUF is memory-mapped from the
        persistent huggingface-cache volume; no torch.compile step needed.
        """
        import urllib.request
        from huggingface_hub import hf_hub_download

        _banner("CONTAINER START — start()")
        _log(f"Model repo : {MODEL_REPO}")
        _log(f"Model file : {MODEL_FILE}")
        _log(f"Served as  : {MODEL_NAME}")
        _log(f"CTX_SIZE   : {os.environ.get('CTX_SIZE', '131072 (default)')}")
        _log(f"llama-server binary: {LLAMA_BIN}")

        _log("Downloading GGUF model (cached after first boot)...")
        t_dl = time.monotonic()
        model_path = hf_hub_download(
            repo_id=MODEL_REPO,
            filename=MODEL_FILE,
            cache_dir="/root/.cache/huggingface",
        )
        _log(f"Model ready: {model_path} ({time.monotonic() - t_dl:.1f}s)")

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
        _wait_for_llama(timeout=900)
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
                with urllib.request.urlopen(req, timeout=60) as resp:
                    status = resp.status
            except Exception as exc:
                status = f"ERROR: {exc!r}"
            _log(f"  warmup pass {i}/3: HTTP {status} ({time.monotonic() - tp:.2f}s)")

        _banner(f"start() COMPLETE — {time.monotonic() - t0:.1f}s total")

    @modal.web_server(port=LLAMA_PORT, startup_timeout=10 * MINUTES)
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
def configure_omp() -> None:
    """Resolve the deployed endpoint URL and patch ~/.omp/agent/models.yml.

    Run after `modal deploy app_llamacpp.py`:

        modal run app_llamacpp.py

    The function derives the URL from ~/.modal.toml (same strategy as app.py).
    The modal-deepseek-r1 provider entry is created or updated (idempotent).
    """
    import pathlib
    import sys

    from ruamel.yaml import YAML

    yaml = YAML()
    yaml.preserve_quotes = True
    yaml.width = 120

    print("=" * 60)
    print("  configure_omp — patching ~/.omp/agent/models.yml")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Resolve the deployed URL
    # ------------------------------------------------------------------
    base_url: str | None = None

    print("\nResolving deployed URL from ~/.modal.toml...")
    try:
        import tomllib

        modal_cfg = pathlib.Path.home() / ".modal.toml"
        with modal_cfg.open("rb") as f:
            cfg = tomllib.load(f)

        # Active profile: MODAL_PROFILE env var → section with {"active": true} → "default".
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
                "--deepseek-r1-70b-llamacpp-llamacppserver-serve.modal.run/v1"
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
            "--deepseek-r1-70b-llamacpp-llamacppserver-serve.modal.run/v1"
        )
        print(
            f"\n[WARN] Could not resolve URL automatically.\n"
            f"       Placeholder written — replace <workspace> manually.\n"
            f"       Run `modal deploy app_llamacpp.py` first if you haven't already.",
            file=sys.stderr,
        )

    # ------------------------------------------------------------------
    # 2. Patch models.yml
    # ------------------------------------------------------------------
    models_path = pathlib.Path(OMP_MODELS_YML)
    if not models_path.exists():
        print(
            f"\n[ERROR] {models_path} not found — is oh-my-pi installed?",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"\nLoading {models_path}...")
    with models_path.open() as f:
        data = yaml.load(f) or {}

    providers = data.setdefault("providers", {})
    action = "Updated" if "modal-deepseek-r1" in providers else "Added"

    providers["modal-deepseek-r1"] = {
        "baseUrl": base_url,
        "api": "openai-completions",
        "auth": "none",
        "models": [
            {
                "id": MODEL_NAME,
                "name": "DeepSeek R1 70B Q4_K_M (Modal H200, llama.cpp, 128k)",
                "input": ["text"],
                "contextWindow": 131072,
                "maxTokens": 8192,
            }
        ],
    }

    with models_path.open("w") as f:
        yaml.dump(data, f)

    print(f"\n{action} provider 'modal-deepseek-r1' in {models_path}")
    print(f"  baseUrl  : {base_url}")
    print(f"  model id : {MODEL_NAME}")
    print(f"  quant    : Q4_K_M (~42.5 GB)")
    print(f"  context  : 131072 tokens (128k)")
    print()
    print("Restart oh-my-pi to pick up the new provider.")
    print("=" * 60)
