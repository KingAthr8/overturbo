from __future__ import annotations

import io
import sys

from engine import worker_composite_layers


def test_composite_summary_is_safe_on_cp1252_streams(monkeypatch):
    stdout_buffer = io.BytesIO()
    stderr_buffer = io.BytesIO()
    stdout = io.TextIOWrapper(stdout_buffer, encoding="cp1252", errors="strict")
    stderr = io.TextIOWrapper(stderr_buffer, encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)

    worker_composite_layers._configure_stdio_for_encoding()
    worker_composite_layers._emit_composite_summary(
        "DEGRADED",
        [{"src": "C:/assets/→/sprite.webp"}],
    )
    stdout.write("→")
    stdout.flush()

    assert stdout.errors == "replace"
    assert stderr.errors == "replace"
    output = stdout_buffer.getvalue().decode("cp1252")
    assert '[COMPOSITE_SUMMARY] {"status": "DEGRADED"' in output
    assert r"\u2192" in output
    assert output.endswith("?")
