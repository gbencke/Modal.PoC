"""
Modal deployment for google/gemma-4-26B-A4B-it (served via RedHatAI FP8-Dynamic quantization)
Serves an OpenAI-compatible vLLM endpoint for use with oh-my-pi.

Deployment
----------
    modal deploy app.py          # build image, deploy, print endpoint URL
    modal run app.py             # configure oh-my-pi automatically after deploy

Manual oh-my-pi config (providers entry written by `modal run app.py`):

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
"""

import os
import subprocess
import threading
import time

import modal

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Back to full-precision bf16 weights — all quantized variants (FP8 compressed-tensors,
# AWQ Marlin) crash on H200 with vLLM 0.19.0. 128k context fits KV cache at 0.95 util.
MODEL_NAME_HF   = "google/gemma-4-26B-A4B-it"
MODEL_NAME      = "google/gemma-4-26B-A4B-it"
SPECULATIVE_DRAFT = "google/gemma-4-26B-A4B-it-assistant"
VLLM_PORT = 8000
MINUTES = 60  # seconds

OMP_MODELS_YML = os.path.expanduser("~/.omp/agent/models.yml")

# ---------------------------------------------------------------------------
# Container image
# ---------------------------------------------------------------------------

vllm_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.9.0-devel-ubuntu22.04",
        add_python="3.12",
    )
    .entrypoint([])  # remove default CUDA entrypoint; vLLM manages its own
    .uv_pip_install(
        "vllm==0.19.0",
        "huggingface-hub[hf_xet]>=0.36",
    )
    .uv_pip_install(
        # Must pin transformers separately: vLLM 0.19.0's transitive resolution
        # pulls in transformers 4.52+ which requires torch.float8_e8m0fnu
        # (PyTorch 2.7+), absent in the PyTorch vLLM 0.19.0 bundles.
        # See: https://github.com/vllm-project/recipes/blob/main/Google/gemma4-modal.py
        "transformers==5.5.0",
    )
    .add_local_file("gemma4_tool_parser_patch.py", "/gemma4_tool_parser_patch.py", copy=True)
    .run_commands(
        # Patch vLLM 0.19.0's Gemma4 streaming tool call parser.
        # Bug #38909: current_text was reconstructed from the buffered delta,
        # causing <|tool_call> tokens held in the buffer to disappear from
        # current_text, which triggered the early-exit and emitted raw tool call
        # text (including <|"|> string delimiters) as plain response content.
        # Fix: keep the original current_text from the caller; use buffered
        # delta only for content emission.
        "python /gemma4_tool_parser_patch.py",
    )
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",       # faster HF downloads via Xet protocol
            "VLLM_SERVER_DEV_MODE": "1",           # enables /sleep and /wake_up endpoints
            "TORCHINDUCTOR_COMPILE_THREADS": "1",  # required for GPU memory snapshot compat
            "VLLM_LOGGING_LEVEL": "DEBUG",         # maximum vLLM verbosity in container logs
        }
    )
)

# ---------------------------------------------------------------------------
# Modal app + volumes
# ---------------------------------------------------------------------------

app = modal.App("gemma4-26b-a4b")

# Model weights — persisted so first-boot download (~52 GB bf16) is not repeated.
hf_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)

# vLLM JIT compilation artifacts — persisted across container restarts.
vllm_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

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


def _stream_subprocess_output(proc: subprocess.Popen, tag: str = "vllm") -> None:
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
# Helper: build vLLM server command
# ---------------------------------------------------------------------------

def _vllm_cmd(*, snapshot_boot: bool) -> list[str]:
    """Return the `vllm serve` argv list.

    snapshot_boot=True  — pre-snapshot startup: small batch limits so warmup
                          completes quickly before /sleep.
    snapshot_boot=False — not used directly; the wake path calls /wake_up
                          on the already-running (sleeping) process.
    """
    max_model_len = os.environ.get("MAX_MODEL_LEN", "131072")

    cmd = [
        "vllm", "serve", MODEL_NAME_HF,
        "--served-model-name", MODEL_NAME,
        "--host", "0.0.0.0",
        "--port", str(VLLM_PORT),
        "--max-model-len", max_model_len,
        "--gpu-memory-utilization", "0.95",
        # Disable multimodal — text-only workload.
        "--limit-mm-per-prompt", '{"image":0,"video":0,"audio":0}',
        "--async-scheduling",
        # Tool-call and reasoning for Gemma 4.
        "--enable-auto-tool-choice",
        "--reasoning-parser", "gemma4",
        "--tool-call-parser", "gemma4",
        # GPU memory snapshot support.
        "--enable-sleep-mode",
        # CUDA graph capture; snapshot preserves compiled graphs.
        "--no-enforce-eager",
        "--tensor-parallel-size", "1",
        # NOTE: speculative decoding (gemma4_assistant) requires transformers >= 5.6
        # which is incompatible with vllm==0.19.0. Omitted until vLLM bumps its
        # transformers floor. Track: github.com/vllm-project/vllm/issues/41967
    ]

    if snapshot_boot:
        # Restrict batch size during warmup so 3 passes finish quickly.
        cmd += [
            "--max-num-seqs", "2",
            "--max-num-batched-tokens", max_model_len,
        ]

    return cmd


# ---------------------------------------------------------------------------
# Helper: wait for vLLM /health
# ---------------------------------------------------------------------------

def _wait_for_vllm(timeout: int = 600) -> None:
    """Poll /health until vLLM is ready, logging every attempt."""
    import urllib.error
    import urllib.request

    url = f"http://127.0.0.1:{VLLM_PORT}/health"
    deadline = time.monotonic() + timeout
    attempt = 0
    while time.monotonic() < deadline:
        attempt += 1
        try:
            with urllib.request.urlopen(url, timeout=5):
                _log(f"vLLM /health OK after {attempt} poll(s)")
                return
        except (urllib.error.URLError, OSError) as exc:
            _log(f"  /health poll #{attempt:>3d}: not ready — {exc!s}")
            time.sleep(2)
    raise TimeoutError(
        f"vLLM did not become healthy within {timeout}s ({attempt} polls)"
    )


# ---------------------------------------------------------------------------
# VllmServer class
# ---------------------------------------------------------------------------

@app.cls(
    image=vllm_image,
    gpu="H200:1",
    scaledown_window=20 * MINUTES,
    timeout=10 * MINUTES,
    volumes={
        "/root/.cache/huggingface": hf_vol,
        "/root/.cache/vllm": vllm_vol,
    },
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)
@modal.concurrent(max_inputs=32)
class VllmServer:

    @modal.enter(snap=True)
    def start(self) -> None:
        """Pre-snapshot boot: start vLLM, warm up, then sleep.

        Runs once on the very first boot before the GPU memory snapshot is
        taken. The snapshot captures the post-warmup sleeping state so
        subsequent boots skip model loading and CUDA graph compilation.
        """
        import urllib.request

        _banner("SNAPSHOT BOOT — start()")
        _log(f"Model (HF)       : {MODEL_NAME_HF}")
        _log(f"Model (served as): {MODEL_NAME}")
        _log(f"Speculative draft: {SPECULATIVE_DRAFT}")
        _log(f"MAX_MODEL_LEN    : {os.environ.get('MAX_MODEL_LEN', '131072 (default)')}")
        _log(f"VLLM_LOGGING_LEVEL: {os.environ.get('VLLM_LOGGING_LEVEL', 'not set')}")

        cmd = _vllm_cmd(snapshot_boot=True)
        _log("vLLM command:")
        for i in range(0, len(cmd), 4):
            _log("  " + " ".join(cmd[i : i + 4]))

        t0 = time.monotonic()
        _log("Launching vLLM subprocess...")
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "VLLM_LOGGING_LEVEL": "DEBUG"},
        )
        _log(f"vLLM subprocess started (pid={self._proc.pid})")
        _stream_subprocess_output(self._proc, tag="vllm")

        _log("Waiting for vLLM /health endpoint...")
        _wait_for_vllm(timeout=600)
        _log(f"vLLM serving — startup took {time.monotonic() - t0:.1f}s")

        _log("Running 3 warmup passes to trigger CUDA graph capture...")
        for i in range(1, 4):
            tp = time.monotonic()
            body = (
                b'{"model":"' + MODEL_NAME.encode() + b'",'
                b'"messages":[{"role":"user","content":"warmup"}],'
                b'"max_tokens":1}'
            )
            req = urllib.request.Request(
                f"http://127.0.0.1:{VLLM_PORT}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    status = resp.status
            except Exception as exc:
                status = f"ERROR: {exc!r}"
            elapsed = time.monotonic() - tp
            _log(f"  warmup pass {i}/3: HTTP {status} ({elapsed:.2f}s)")

        _log("Sending /sleep to vLLM (offloads KV cache; ready for GPU snapshot)...")
        ts = time.monotonic()
        try:
            urllib.request.urlopen(
                f"http://127.0.0.1:{VLLM_PORT}/sleep",
                data=b"{}",
                timeout=30,
            )
            _log(f"/sleep acknowledged ({time.monotonic() - ts:.2f}s) — snapshot can proceed")
        except Exception as exc:
            _log(f"[WARN] /sleep returned error (non-fatal, continuing): {exc}")

        _banner(f"start() COMPLETE — {time.monotonic() - t0:.1f}s total")

    @modal.enter(snap=False)
    def wake(self) -> None:
        """Post-snapshot restore: wake the sleeping vLLM process.

        Runs on every container boot after the snapshot is restored. The vLLM
        process is already running (restored from snapshot) but sleeping; we
        send /wake_up to resume serving.
        """
        import urllib.request

        _banner("SNAPSHOT RESTORE — wake()")
        t0 = time.monotonic()
        _log(f"Sending /wake_up to vLLM on port {VLLM_PORT}...")
        try:
            urllib.request.urlopen(
                f"http://127.0.0.1:{VLLM_PORT}/wake_up",
                data=b"{}",
                timeout=60,
            )
            _log(f"/wake_up acknowledged ({time.monotonic() - t0:.2f}s)")
            _log(f"vLLM live on port {VLLM_PORT} — container ready to serve")
        except Exception as exc:
            _log(f"[WARN] /wake_up returned error: {exc}")

        _banner(f"wake() COMPLETE — {time.monotonic() - t0:.2f}s total")

    @modal.web_server(port=VLLM_PORT, startup_timeout=10 * MINUTES)
    def serve(self) -> None:
        """Expose vLLM's HTTP server as a Modal web endpoint.

        The vLLM subprocess started in start() already owns port 8000.
        This method body is a no-op — Modal's web_server decorator wires the
        container port to the public HTTPS URL automatically.
        """


# ---------------------------------------------------------------------------
# Local entrypoint: auto-configure oh-my-pi after deploy
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def configure_omp() -> None:
    """Resolve the deployed endpoint URL and patch ~/.omp/agent/models.yml.

    Run after `modal deploy app.py`:

        modal run app.py

    The function attempts two strategies to discover the URL:
    1. Modal Python SDK  — modal.Cls.lookup() → Function.web_url
    2. ~/.modal.toml     — derive URL from workspace_username field

    The modal-gemma4 provider entry is created or updated (idempotent).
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

    # Derive the deployed URL from ~/.modal.toml.
    # The active profile name is the workspace slug used in endpoint hostnames.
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
                "--gemma4-26b-a4b-vllmserver-serve.modal.run/v1"
            )
            print(f"  workspace : {workspace!r}")
            print(f"  URL       : {base_url}")
        else:
            print("  Could not determine workspace from profile")
    except Exception as exc:
        print(f"  Could not read ~/.modal.toml: {exc}")

    if not base_url:
        base_url = (
            "https://<workspace>--gemma4-26b-a4b-vllmserver-serve.modal.run/v1"
        )
        print(
            f"\n[WARN] Could not resolve URL automatically.\n"
            f"       Placeholder written — replace <workspace> manually.\n"
            f"       Run `modal deploy app.py` first if you haven't already.",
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
    action = "Updated" if "modal-gemma4" in providers else "Added"

    providers["modal-gemma4"] = {
        "baseUrl": base_url,
        "api": "openai-completions",
        "auth": "none",
        "models": [
            {
                "id": MODEL_NAME,
                "name": "Gemma 4 26B (Modal H200, 128k)",
                "input": ["text"],
                "contextWindow": 131072,
                "maxTokens": 8192,
            }
        ],
    }

    with models_path.open("w") as f:
        yaml.dump(data, f)

    print(f"\n{action} provider 'modal-gemma4' in {models_path}")
    print(f"  baseUrl  : {base_url}")
    print(f"  model id : {MODEL_NAME}")
    print(f"  context  : 131072 tokens (128k)")
    print()
    print("Restart oh-my-pi to pick up the new provider.")
    print("=" * 60)
