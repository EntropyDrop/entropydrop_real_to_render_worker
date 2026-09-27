from contextlib import nullcontext

import pytest

import tasks


@pytest.fixture(autouse=True)
def isolated_stage_lock(monkeypatch):
    # Unit tests run synchronously and must never connect to production Redis.
    monkeypatch.setattr(tasks, "stage_task_lock", lambda log_id: nullcontext(True))
