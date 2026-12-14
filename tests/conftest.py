import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

for _k in ("ANTHROPIC_API_KEY", "DSA_HF_MODEL"):
    os.environ.pop(_k, None)

from dsa import DroneSecurityAgent, load_feed  # noqa: E402


def run(name):
    a = DroneSecurityAgent()
    a.run(load_feed(name))
    return a


@pytest.fixture(scope="module")
def daily():
    return run("daily_patrol")


@pytest.fixture(scope="module")
def emergency():
    return run("emergency")


@pytest.fixture(scope="module")
def quiet():
    return run("quiet_day")


def alerts_of(agent, rule=None, at=None):
    out = agent.index.query_alerts()
    if rule:
        out = [a for a in out if a["rule_id"] == rule]
    if at:
        out = [a for a in out if a["ts"][11:16] == at]
    return out
