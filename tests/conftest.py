"""Shared test setup: run from the project root, load the engine and the demo customers once."""

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # src/ and the tests use paths relative to the project root

from src.engine import PrecheckEngine  # noqa: E402


@pytest.fixture(scope="session")
def engine() -> PrecheckEngine:
    return PrecheckEngine("models")


@pytest.fixture(scope="session")
def demo_customers() -> list[dict]:
    return json.loads(Path("demo/demo_customers.json").read_text(encoding="utf-8"))
