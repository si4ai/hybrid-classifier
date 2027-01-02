"""disable local CLI telemetry during tests, including subprocesses."""
import os

import pytest

os.environ["AED_TELEMETRY_PATH"] = "off"


@pytest.fixture(autouse=True)
def _isolate_cli_telemetry(monkeypatch):
    monkeypatch.setenv("AED_TELEMETRY_PATH", "off")
