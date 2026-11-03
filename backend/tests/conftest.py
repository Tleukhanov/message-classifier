"""Test defaults: never call a real LLM provider from the test suite."""

import os

os.environ.setdefault("LLM_ENABLED", "false")
