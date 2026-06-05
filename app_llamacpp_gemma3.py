"""
Modal deployment for google/gemma-3-27b-it via llama.cpp.
Uses bartowski's Q4_K_M GGUF quantization (~16.6 GB) on an H200 GPU.
Provides an OpenAI-compatible endpoint for use with oh-my-pi.

The model is gated on Hugging Face (Gemma license). You must have accepted
the license at https://huggingface.co/google/gemma-3-27b-it and created a
Modal secret named "huggingface-secret" with key HF_TOKEN before deploying.

Deployment
----------
    modal deploy app_llamacpp_gemma3.py    # pull image, deploy, print endpoint URL
    modal run app_llamacpp_gemma3.py       # configure oh-my-pi after deploy
"""

import os
import subprocess
import threading
import time

import modal

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL_REPO = "bartowski/google_gemma-3-27b-it-GGUF"
MODEL_FILE = "google_gemma-3-27b-it-Q4_K_M.gguf"  # 16.55 GB, single file
MODEL_NAME = "google/gemma-3-27b-it"               # alias in /v1/models
LLAMA_PORT = 8000
MINUTES    = 60  # seconds

# llama-server binary path inside ghcr.io/ggml-org/llama.cpp:server-cuda
LLAMA_BIN  = "/app/llama-server"

OMP_MODELS_YML = os.path.expanduser("~/.omp/agent/models.yml")

# ---------------------------------------------------------------------------
# Container image
# ---------------------------------------------------------------------------

llama_image = (
    modal.Image.from_registry(
        "ghcr.io/ggml-org/llama.cpp:server-cuda",
        add_python="3.12",
    )
    .entrypoint([])
    .uv_pip_install(
        "huggingface-hub[hf_xet]>=0.36",
    )
    .add_local_file(
        "gemma3_tool_use.jinja",
        "/app/gemma3_tool_use.jinja",
        copy=True,
    )
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
        }
    )
)

# ---------------------------------------------------------------------------
# Modal app + volumes
# ---------------------------------------------------------------------------

app = modal.App("gemma3-27b-llamacpp")

hf_vol    = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
llama_vol = modal.Volume.from_name("llama-cache",       create_if_missing=True)

# ---------------------------------------------------------------------------
# Verbose logging helpers
# ---------------------------------------------------------------------------

def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _log(msg: str) -> None:
    print(f"[{_ts()}] {msg}", flush=True)


def _banner(title: str) -> None:
    bar = "=" * 60
    _log(bar)
    _log(f"  {title}")
    _log(bar)


def _stream_subprocess_output(proc: subprocess.Popen, tag: str = "llama") -> None:
    def _pipe(stream, prefix: str) -> None:
        for raw in iter(stream.readline, b""):
            line = raw.decode(errors="replace").rstrip("\n")
            if line:
                print(f"[{_ts()}][{prefix}] {line}", flush=True)

    threading.Thread(target=_pipe, args=(proc.stdout, f"{tag}:stdout"), daemon=True).start()
    threading.Thread(target=_pipe, args=(proc.stderr, f"{tag}:stderr"), daemon=True).start()


# ---------------------------------------------------------------------------
# Helper: build llama-server command
# ---------------------------------------------------------------------------

def _llama_cmd(*, model_path: str) -> list[str]:
    """Return the llama-server argv list.

    CTX_SIZE — context window (default 131072 = 128k). Gemma 3 was trained
               with 128k context; SWA layers use a 4096-token sliding window
               and global attention layers handle long-range dependencies.

    Memory budget on H200 (141 GB) with one slot:
      model Q4_K_M  : ~17 GB
      KV cache f16  : 1 × 131072 tokens × ~440 KB/token ≈ 55 GB
      total         : ~72 GB — comfortable within 141 GB
    """
    ctx_size = os.environ.get("CTX_SIZE", "131072")

    return [
        LLAMA_BIN,
        "--model",    model_path,
        "--alias",    MODEL_NAME,
        "--host",     "0.0.0.0",
        "--port",     str(LLAMA_PORT),
        "--ctx-size", ctx_size,
        "--n-gpu-layers", "all",
        "--flash-attn", "on",
        "--parallel", "1",
        "--cont-batching",
        "--cache-prompt",
        "--swa-full",
        "--jinja",
        # Tool-aware template: the GGUF embeds a basic template with no tool
        # support (supports_tools=false). Override it with our Jinja template
        # that injects tool definitions and triggers llama.cpp's Generic
        # tool-call handler (JSON grammar-constrained output → tool_calls).
        "--chat-template-file", "/app/gemma3_tool_use.jinja",
        "--log-timestamps",
        "--verbose",
    ]


# ---------------------------------------------------------------------------
# Helper: wait for llama-server /health
# ---------------------------------------------------------------------------

def _wait_for_llama(timeout: int = 900) -> None:
    """Poll /health until llama-server returns 200.

    Returns 503 while in SERVER_STATE_LOADING_MODEL (KV cache + CUDA graph
    init). Log at reduced rate to avoid noise.
    """
    import urllib.error
    import urllib.request

    url = f"http://127.0.0.1:{LLAMA_PORT}/health"
    deadline = time.monotonic() + timeout
    attempt  = 0
    last_503 = 0.0
    while time.monotonic() < deadline:
        attempt += 1
        try:
            with urllib.request.urlopen(url, timeout=5):
                _log(f"llama-server /health OK after {attempt} poll(s)")
                return
        except urllib.error.HTTPError as exc:
            if exc.code == 503:
                now = time.monotonic()
                if now - last_503 >= 30:
                    elapsed = now - (deadline - timeout)
                    _log(f"  /health poll #{attempt:>3d}: 503 loading ({elapsed:.0f}s elapsed) …")
                    last_503 = now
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
        """Download GGUF model (cached after first boot), start llama-server,
        wait for /health, then run 3 warmup passes to prime CUDA kernels.

        Requires the 'huggingface-secret' Modal secret with HF_TOKEN set
        to a token that has accepted the Gemma license at:
          https://huggingface.co/google/gemma-3-27b-it
        """
        import urllib.request
        from huggingface_hub import hf_hub_download

        _banner("CONTAINER START — start()")
        _log(f"Model repo : {MODEL_REPO}")
        _log(f"Model file : {MODEL_FILE}")
        _log(f"Served as  : {MODEL_NAME}")
        _log(f"CTX_SIZE   : {os.environ.get('CTX_SIZE', '131072 (default)')}")
        _log(f"HF_TOKEN   : {'set' if os.environ.get('HF_TOKEN') else 'NOT SET (will fail for gated model)'}")

        _log("Downloading GGUF model (cached after first boot)...")
        t_dl = time.monotonic()
        model_path = hf_hub_download(
            repo_id=MODEL_REPO,
            filename=MODEL_FILE,
            cache_dir="/root/.cache/huggingface",
            token=os.environ.get("HF_TOKEN"),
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
        """Expose llama-server's HTTP port as a Modal web endpoint."""


# ---------------------------------------------------------------------------
# Local entrypoint: auto-configure oh-my-pi after deploy
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def configure_omp() -> None:
    """Resolve the deployed endpoint URL and patch ~/.omp/agent/models.yml.

    Run after `modal deploy app_llamacpp_gemma3.py`:

        modal run app_llamacpp_gemma3.py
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
                "--gemma3-27b-llamacpp-llamacppserver-serve.modal.run/v1"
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
            "--gemma3-27b-llamacpp-llamacppserver-serve.modal.run/v1"
        )
        print(
            f"\n[WARN] Could not resolve URL automatically.\n"
            f"       Placeholder written — replace <workspace> manually.",
            file=sys.stderr,
        )

    models_path = pathlib.Path(OMP_MODELS_YML)
    if not models_path.exists():
        print(f"\n[ERROR] {models_path} not found — is oh-my-pi installed?", file=sys.stderr)
        sys.exit(1)

    print(f"\nLoading {models_path}...")
    with models_path.open() as f:
        data = yaml.load(f) or {}

    providers = data.setdefault("providers", {})
    action = "Updated" if "modal-gemma3" in providers else "Added"

    providers["modal-gemma3"] = {
        "baseUrl": base_url,
        "api": "openai-completions",
        "auth": "none",
        "models": [
            {
                "id": MODEL_NAME,
                "name": "Gemma 3 27B Q4_K_M (Modal H200, llama.cpp, 128k)",
                "input": ["text", "image"],
                "contextWindow": 131072,
                "maxTokens": 8192,
            }
        ],
    }

    with models_path.open("w") as f:
        yaml.dump(data, f)

    print(f"\n{action} provider 'modal-gemma3' in {models_path}")
    print(f"  baseUrl  : {base_url}")
    print(f"  model id : {MODEL_NAME}")
    print(f"  quant    : Q4_K_M (~16.6 GB)")
    print(f"  context  : 131072 tokens (128k)")
    print()
    print("Restart oh-my-pi to pick up the new provider.")
    print("=" * 60)
