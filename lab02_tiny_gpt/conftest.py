"""Shared pytest setup.

Tests marked @pytest.mark.student cover code you write yourself. While a stub
still raises NotImplementedError, the test is reported as SKIPPED with a TODO
message instead of failing, so CI stays green on the scaffolding.
Run `pytest -rs` to see your remaining TODO list.
Once you implement a step, its tests run for real and must pass.
"""

import pytest
import torch


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if (
        call.excinfo is not None
        and call.excinfo.errisinstance(NotImplementedError)
        and item.get_closest_marker("student") is not None
    ):
        rep.outcome = "skipped"
        rep.longrepr = (str(item.path), item.location[1] or 0, f"TODO: {call.excinfo.value}")


@pytest.fixture(autouse=True)
def _seed_everything():
    """Every test starts from the same random state."""
    torch.manual_seed(42)
    yield
