"""训练计划校验接口与领域逻辑测试（基于真实数据集）。"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import data
import main
import plan

client = TestClient(main.app)
RAW = json.loads(data.DATA_FILE.read_text(encoding="utf-8"))
FIRST = RAW[0]
FIRST_ID = FIRST["id"]


def post(items: object) -> object:
    return client.post("/api/plan/validate", json={"items": items})


def test_normalize_uses_real_dataset_fields() -> None:
    res = post([{"exerciseId": FIRST_ID, "sets": 3, "reps": 12, "restSec": 60}])
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    p = body["plan"]
    assert p["version"] == plan.PLAN_VERSION
    assert p["itemCount"] == 1
    item = p["items"][0]
    assert item["exerciseId"] == FIRST_ID
    assert item["name"] == FIRST["name"]
    assert item["gifUrl"] == "/media/" + FIRST["gif_url"].split("/")[-1]
    assert item["gifUrl"].endswith(".gif")
    assert item["sets"] == 3 and item["reps"] == 12 and item["restSec"] == 60
    assert item["durationSec"] is None
    assert item["estimatedSeconds"] == 3 * 12 * plan.REP_SECONDS + 60 * 2
    assert p["estimatedSeconds"] == item["estimatedSeconds"]
    assert p["updatedAt"]


def test_dataset_has_no_duration_field() -> None:
    """真实数据没有 duration 字段，因此次数型为默认路径。"""
    assert all("duration" not in row for row in RAW)


def test_duration_sec_used_when_provided() -> None:
    res = post([{"exerciseId": FIRST_ID, "sets": 2, "durationSec": 45, "restSec": 15}])
    assert res.status_code == 200
    item = res.json()["plan"]["items"][0]
    assert item["durationSec"] == 45
    assert item["reps"] is None
    assert item["estimatedSeconds"] == 2 * 45 + 15 * 1


def test_estimated_seconds_formula_sums_items() -> None:
    second = RAW[1]["id"]
    res = post(
        [
            {"exerciseId": FIRST_ID, "sets": 3, "reps": 10, "restSec": 30},
            {"exerciseId": second, "sets": 4, "reps": 8, "restSec": 0},
        ]
    )
    assert res.status_code == 200
    p = res.json()["plan"]
    expected = (3 * 10 * plan.REP_SECONDS + 30 * 2) + (4 * 8 * plan.REP_SECONDS + 0)
    assert p["estimatedSeconds"] == expected
    assert p["itemCount"] == 2


@pytest.mark.parametrize(
    "item",
    [
        {"exerciseId": FIRST_ID, "sets": 0, "reps": 10, "restSec": 0},
        {"exerciseId": FIRST_ID, "sets": 21, "reps": 10, "restSec": 0},
        {"exerciseId": FIRST_ID, "sets": 3, "reps": 0, "restSec": 0},
        {"exerciseId": FIRST_ID, "sets": 3, "reps": 201, "restSec": 0},
        {"exerciseId": FIRST_ID, "sets": 3, "durationSec": 0, "restSec": 0},
        {"exerciseId": FIRST_ID, "sets": 3, "durationSec": 3601, "restSec": 0},
        {"exerciseId": FIRST_ID, "sets": 3, "reps": 10, "restSec": -1},
        {"exerciseId": FIRST_ID, "sets": 3, "reps": 10, "restSec": 601},
    ],
)
def test_range_violations_return_422(item: dict) -> None:
    res = post([item])
    assert res.status_code == 422
    body = res.json()
    assert body["ok"] is False
    assert body["errors"] and body["errors"][0]["index"] == 0
    assert body["errors"][0]["message"]


@pytest.mark.parametrize(
    "item",
    [
        {"exerciseId": FIRST_ID, "sets": 1, "reps": 1, "restSec": 0},
        {"exerciseId": FIRST_ID, "sets": 20, "reps": 200, "restSec": 600},
        {"exerciseId": FIRST_ID, "sets": 1, "durationSec": 1, "restSec": 0},
        {"exerciseId": FIRST_ID, "sets": 20, "durationSec": 3600, "restSec": 600},
    ],
)
def test_range_boundaries_accepted(item: dict) -> None:
    assert post([item]).status_code == 200


def test_reps_and_duration_conflict() -> None:
    res = post([{"exerciseId": FIRST_ID, "sets": 3, "reps": 10, "durationSec": 30, "restSec": 0}])
    assert res.status_code == 422
    err = res.json()["errors"][0]
    assert err["index"] == 0
    assert "只能填写一项" in err["message"]


def test_missing_reps_and_duration() -> None:
    res = post([{"exerciseId": FIRST_ID, "sets": 3, "restSec": 0}])
    assert res.status_code == 422
    assert "请填写" in res.json()["errors"][0]["message"]


def test_unknown_exercise_id() -> None:
    res = post([{"exerciseId": "9999", "sets": 3, "reps": 10, "restSec": 0}])
    assert res.status_code == 422
    err = res.json()["errors"][0]
    assert err["field"] == "exerciseId"
    assert "9999" in err["message"]


def test_duplicate_exercise_id_reports_index() -> None:
    res = post(
        [
            {"exerciseId": FIRST_ID, "sets": 3, "reps": 10, "restSec": 0},
            {"exerciseId": FIRST_ID, "sets": 2, "reps": 5, "restSec": 0},
        ]
    )
    assert res.status_code == 422
    err = res.json()["errors"][0]
    assert err["index"] == 1
    assert err["field"] == "exerciseId"
    assert "重复" in err["message"]


def test_non_integer_params_rejected() -> None:
    res = post([{"exerciseId": FIRST_ID, "sets": "3", "reps": 10, "restSec": 0}])
    assert res.status_code == 422
    assert "整数" in res.json()["errors"][0]["message"]


def test_empty_plan_is_valid() -> None:
    res = post([])
    assert res.status_code == 200
    p = res.json()["plan"]
    assert p["items"] == [] and p["itemCount"] == 0 and p["estimatedSeconds"] == 0


def test_malformed_body_returns_422() -> None:
    assert client.post("/api/plan/validate", json={"items": "x"}).status_code == 422
    assert client.post("/api/plan/validate", json={}).status_code == 422
    assert client.post("/api/plan/validate", json=[]).status_code == 422


def test_response_has_no_secrets() -> None:
    res = post([{"exerciseId": FIRST_ID, "sets": 3, "reps": 10, "restSec": 0}])
    text = json.dumps(res.json(), ensure_ascii=False)
    for key in ("api_key", "apiKey", "sk-", "token", "base_url", "authorization"):
        assert key not in text


def test_gif_url_comes_from_dataset_not_client() -> None:
    """前端传入的名称与 GIF 只作展示辅助，后端以真实数据覆盖。"""
    res = client.post(
        "/api/plan/validate",
        json={
            "items": [
                {
                    "exerciseId": FIRST_ID,
                    "name": "伪造名称",
                    "gifUrl": "/media/evil.gif",
                    "sets": 3,
                    "reps": 10,
                    "restSec": 0,
                }
            ]
        },
    )
    assert res.status_code == 200
    item = res.json()["plan"]["items"][0]
    assert item["name"] == FIRST["name"]
    assert item["gifUrl"] == "/media/" + FIRST["gif_url"].split("/")[-1]
    assert "images/" not in json.dumps(res.json(), ensure_ascii=False)
