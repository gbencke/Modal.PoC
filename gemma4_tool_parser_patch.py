#!/usr/bin/env python3
"""
Patch script applied at image build time (via .run_commands()) to fix
known vLLM 0.19.0 bugs in the Gemma4 streaming tool call parser:

  Bug #38909 / PR #38909 — current_text reconstructed from buffered delta
    causes <|tool_call> to be emitted as raw content when the token was
    held by _buffer_delta_text.

  Related to #38910 / PR #38945 — <|"|> string delimiters leak into
    streamed content / produce malformed JSON.

Fix: keep the original current_text from the caller; use the buffered
delta only for content emission. The _parse_gemma4_args already handles
<|"|> correctly once the current_text is accurate.
"""

import pathlib
import re

TARGET = pathlib.Path(
    "/usr/local/lib/python3.12/site-packages/vllm/tool_parsers/gemma4_tool_parser.py"
)

src = TARGET.read_text()

# ------------------------------------------------------------------
# Fix: replace the current_text reconstruction in
# extract_tool_calls_streaming so it uses the original caller's
# current_text instead of previous_text + buffered_delta.
# ------------------------------------------------------------------
OLD = """\
        # Buffer delta text to handle multi-token special sequences
        delta_text = self._buffer_delta_text(delta_text)
        # Reconstruct current_text after buffering to stay in sync
        current_text = previous_text + delta_text

        # If no tool call token seen yet, emit as content
        if self.tool_call_start_token not in current_text:
            if delta_text:
                return DeltaMessage(content=delta_text)
            return None"""

NEW = """\
        # Buffer delta for emission only; keep the original current_text
        # from the caller for parsing/tag-counting.
        # Bug #38909: reconstructing current_text from buffered_delta
        # caused <|tool_call> tokens held in the buffer to disappear from
        # current_text, triggering the early-exit below and emitting the
        # raw tool call text as plain content.
        buffered_delta = self._buffer_delta_text(delta_text)

        # If no tool call token seen yet, emit buffered delta as content
        if self.tool_call_start_token not in current_text:
            if buffered_delta:
                return DeltaMessage(content=buffered_delta)
            return None

        # Shadow delta_text with the buffered version so downstream
        # emission paths (Case 1 / default) use the safe delta.
        delta_text = buffered_delta"""

if OLD not in src:
    print("WARNING: expected pattern not found — already patched or source changed.")
    print("Looking for pattern in source...")
    # Show what's in the method to help diagnose
    idx = src.find("def extract_tool_calls_streaming")
    if idx != -1:
        print(src[idx:idx+600])
    exit(1)

patched = src.replace(OLD, NEW, 1)
assert OLD not in patched, "replacement failed"
TARGET.write_text(patched)
print(f"Patched {TARGET}")
print("  Fix: current_text no longer reconstructed from buffered delta (bug #38909)")
