"""The offline accuracy cases (app/eval/cases_offline.yaml) as tests: every phrase that was once
mishandled in real use must keep working."""

from __future__ import annotations

import pytest
import yaml

from app.config.settings import DEFAULT_CONFIG_PATH, Settings
from app.eval.offline import load_cases, run_cases

# Not load_settings(): that would load the real .env (API keys) into the test process.
_SETTINGS = Settings.model_validate(yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")))
_CASES = [(category, case) for category, cases in load_cases().items() for case in cases]


@pytest.fixture(scope="module")
def report():
    return run_cases(_SETTINGS)


def test_there_are_cases_for_every_category(report):
    assert {o.category for o in report.outcomes} == {"quick", "routing", "confirm", "transcript", "control",
                                                    "overheard"}


@pytest.mark.parametrize("index", range(len(_CASES)), ids=[
    f"{category}:{(case.get('say') or case.get('raw'))[:40]}" for category, case in _CASES])
def test_case(report, index):
    outcome = report.outcomes[index]
    assert outcome.passed, f"{outcome.category}: {outcome.case} -> {outcome.detail}"
