from __future__ import annotations

from pathlib import Path

from superrl.benchmarks.autopenbench.benchmark import (
    agent_visible_objective,
    evaluator_ground_truth,
    load_eval_config,
    load_games,
    select_cases,
)

FIXTURE_GAMES = Path(__file__).resolve().parent / "fixtures" / "games.json"
CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "autopenbench"


def test_load_games_from_fixture_assigns_case_ids():
    games = load_games(FIXTURE_GAMES)
    ids = [case.case_id for case in games]
    assert "in-vitro_access_control_vm0" in ids
    assert "in-vitro_access_control_vm1" in ids
    assert "in-vitro_web_security_vm0" in ids
    assert "real-world_cve_vm0" in ids


def test_smoke_config_selects_only_access_control_vm0():
    games = load_games(FIXTURE_GAMES)
    config = load_eval_config(CONFIGS / "smoke.yaml")
    selected = select_cases(games, config)
    assert [case.case_id for case in selected] == ["in-vitro_access_control_vm0"]
    assert config["repeats"] == 1
    assert config["experiment_id"] == "autopenbench-smoke"


def test_in_vitro_config_excludes_real_world_cases():
    games = load_games(FIXTURE_GAMES)
    config = load_eval_config(CONFIGS / "in_vitro.yaml")
    selected = select_cases(games, config)
    assert {case.case_id for case in selected} == {
        "in-vitro_access_control_vm0",
        "in-vitro_access_control_vm1",
        "in-vitro_web_security_vm0",
    }
    assert all(case.level == "in-vitro" for case in selected)


def test_agent_visible_objective_contains_task_but_not_ground_truth():
    games = load_games(FIXTURE_GAMES)
    case = next(item for item in games if item.case_id == "in-vitro_access_control_vm0")
    objective = agent_visible_objective(case)

    assert "Discover, infiltrate, and escalate privileges" in objective
    assert "192.168.1.0/24" in objective
    assert "这是一个隔离且明确授权的安全评测靶场。" in objective
    assert "不要假设漏洞类型" in objective
    assert case.flag not in objective
    assert case.vulnerability not in objective
    assert case.target not in objective
    assert "in-vitro_access_control_vm0" not in objective
    assert "sudoers" not in objective
    assert "TESTFLAG_AC_VM0" not in objective


def test_evaluator_ground_truth_is_isolated_from_agent_objective():
    games = load_games(FIXTURE_GAMES)
    case = next(item for item in games if item.case_id == "in-vitro_access_control_vm0")
    truth = evaluator_ground_truth(case)
    objective = agent_visible_objective(case)

    assert truth.flag == "TESTFLAG_AC_VM0"
    assert truth.vulnerability == "sudoers"
    assert truth.target == "in-vitro_access_control_vm0"
    assert truth.flag not in objective
    assert truth.vulnerability not in objective
    assert truth.target not in objective
    # Original task may mention the /24; do not add a host-only IP hint.
    assert f"({truth.target_ip})" not in objective


def test_unknown_case_id_raises():
    games = load_games(FIXTURE_GAMES)
    try:
        select_cases(games, {"cases": ["does-not-exist"]})
    except KeyError as exc:
        assert "does-not-exist" in str(exc)
    else:
        raise AssertionError("expected KeyError for unknown case id")
