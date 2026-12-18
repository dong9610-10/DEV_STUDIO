"""DEV STUDIO V1 자동 확인.

EVALUATION.md의 평가 사례 8건과 추가 경계 사례, 그리고 LangGraph 연결을
API 키 없이 확인한다. 실행: `python -m pytest -q`

테스트는 임시 폴더의 state.json을 쓰므로 작업 중인 data/state.json을 건드리지 않는다.
"""

import json

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import storage
import tools
from agent import build_agent


@pytest.fixture(autouse=True)
def fresh_state(tmp_path, monkeypatch):
    """사례마다 초기 데이터에서 시작한다(`python storage.py`와 같은 효과)."""
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    monkeypatch.setattr(storage, "STATE_PATH", tmp_path / "state.json")
    storage.reset_data()


def issues():
    return {issue["id"]: issue for issue in storage.load_data()["issues"]}


def saved_text():
    return storage.STATE_PATH.read_text(encoding="utf-8")


# ---------- 평가 사례 8건 ----------

def test_D_N1_list_all():
    before = saved_text()
    result = tools.list_issues("PROJ-001")
    assert result["ok"] is True
    assert [i["id"] for i in result["data"]["issues"]] == ["ISSUE-001", "ISSUE-002", "ISSUE-003"]
    assert set(result["data"]["issues"][0]) == {"id", "title", "status", "priority"}
    assert saved_text() == before


def test_D_N2_list_in_progress():
    before = saved_text()
    result = tools.list_issues("PROJ-001", "IN_PROGRESS")
    assert [i["id"] for i in result["data"]["issues"]] == ["ISSUE-002"]
    assert saved_text() == before


def test_D_N3_create_issue():
    result = tools.create_issue("PROJ-001", "오류 메시지 수정", "HIGH")
    assert result["ok"] is True
    assert result["data"] == {
        "id": "ISSUE-004",
        "project_id": "PROJ-001",
        "title": "오류 메시지 수정",
        "status": "TODO",
        "priority": "HIGH",
    }
    after = issues()
    assert len(after) == 4
    assert after["ISSUE-004"]["status"] == "TODO"


def test_D_N4_todo_to_in_progress():
    result = tools.update_issue_status("ISSUE-001", "IN_PROGRESS")
    assert result["ok"] is True
    assert result["data"]["previous_status"] == "TODO"
    assert result["data"]["new_status"] == "IN_PROGRESS"
    after = issues()
    assert after["ISSUE-001"]["status"] == "IN_PROGRESS"
    assert after["ISSUE-002"]["status"] == "IN_PROGRESS"  # 원래 값 그대로
    assert after["ISSUE-003"]["status"] == "DONE"


def test_D_N5_in_progress_to_done():
    result = tools.update_issue_status("ISSUE-002", "DONE")
    assert result["ok"] is True
    after = issues()
    assert after["ISSUE-002"]["status"] == "DONE"
    assert after["ISSUE-001"]["status"] == "TODO"
    assert after["ISSUE-003"]["status"] == "DONE"


def test_D_E1_create_unknown_project():
    before = saved_text()
    result = tools.create_issue("PROJ-999", "오류 메시지 수정", "HIGH")
    assert result["ok"] is False
    assert result["error"]["code"] == "NOT_FOUND"
    assert len(issues()) == 3
    assert saved_text() == before


def test_D_E2_undefined_status():
    before = saved_text()
    result = tools.update_issue_status("ISSUE-001", "CANCELLED")
    assert result["error"]["code"] == "INVALID_INPUT"
    assert issues()["ISSUE-001"]["status"] == "TODO"
    assert saved_text() == before


def test_D_E3_skip_step():
    before = saved_text()
    result = tools.update_issue_status("ISSUE-001", "DONE")
    assert result["error"]["code"] == "INVALID_TRANSITION"
    assert issues()["ISSUE-001"]["status"] == "TODO"
    assert saved_text() == before


# ---------- 서브 퀘스트 체크 항목의 나머지 조건 ----------

def test_list_unknown_project_and_bad_status():
    assert tools.list_issues("PROJ-999")["error"]["code"] == "NOT_FOUND"
    assert tools.list_issues("PROJ-001", "CANCELLED")["error"]["code"] == "INVALID_INPUT"


def test_list_no_match_returns_empty_list():
    tools.update_issue_status("ISSUE-002", "DONE")  # IN_PROGRESS 이슈를 없앤다
    result = tools.list_issues("PROJ-001", "IN_PROGRESS")
    assert result["ok"] is True
    assert result["data"]["issues"] == []


@pytest.mark.parametrize("title", ["", "   ", None])
def test_create_empty_title(title):
    before = saved_text()
    assert tools.create_issue("PROJ-001", title, "HIGH")["error"]["code"] == "INVALID_INPUT"
    assert saved_text() == before


@pytest.mark.parametrize("priority", ["URGENT", "high", "", None])
def test_create_bad_priority(priority):
    before = saved_text()
    assert tools.create_issue("PROJ-001", "제목", priority)["error"]["code"] == "INVALID_INPUT"
    assert saved_text() == before


def test_create_twice_gets_distinct_ids():
    first = tools.create_issue("PROJ-001", "첫째", "LOW")["data"]["id"]
    second = tools.create_issue("PROJ-001", "둘째", "LOW")["data"]["id"]
    assert (first, second) == ("ISSUE-004", "ISSUE-005")
    assert len(issues()) == 5


def test_update_unknown_issue():
    assert tools.update_issue_status("ISSUE-999", "DONE")["error"]["code"] == "NOT_FOUND"


def test_update_same_status_is_success_without_change():
    before = saved_text()
    result = tools.update_issue_status("ISSUE-001", "TODO")
    assert result["ok"] is True
    assert result["data"]["changed"] is False
    assert saved_text() == before


@pytest.mark.parametrize(
    "issue_id, new_status",
    [("ISSUE-002", "TODO"), ("ISSUE-003", "IN_PROGRESS"), ("ISSUE-003", "TODO")],
)
def test_update_backward_is_rejected(issue_id, new_status):
    before = saved_text()
    assert tools.update_issue_status(issue_id, new_status)["error"]["code"] == "INVALID_TRANSITION"
    assert saved_text() == before


# ---------- LangGraph 연결 (가짜 모델 사용, API 키 불필요) ----------

class ScriptedModel(FakeMessagesListChatModel):
    """미리 정한 응답을 차례로 돌려주는 가짜 모델. bind_tools는 받은 도구만 기록한다."""

    bound_tool_names: list = []

    def bind_tools(self, tools, **kwargs):
        self.bound_tool_names.extend(tool.name for tool in tools)
        return self


def tool_call(name, args, call_id="call_1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def test_graph_runs_tool_then_returns_to_model_then_ends():
    model = ScriptedModel(responses=[
        tool_call("create_issue", {"project_id": "PROJ-001", "title": "오류 메시지 수정", "priority": "HIGH"}),
        AIMessage(content="ISSUE-004를 등록했습니다."),
    ])
    graph = build_agent(model)
    assert model.bound_tool_names == ["list_issues", "create_issue", "update_issue_status"]

    result = graph.invoke(
        {"messages": [HumanMessage(content="PROJ-001에 '오류 메시지 수정' 이슈를 HIGH로 등록해줘")]},
        config={"recursion_limit": 12},
    )
    kinds = [type(message).__name__ for message in result["messages"]]
    assert kinds == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]

    tool_message = result["messages"][2]
    assert isinstance(tool_message, ToolMessage)
    payload = json.loads(tool_message.content)
    assert payload["ok"] is True and payload["data"]["id"] == "ISSUE-004"
    assert result["messages"][-1].content == "ISSUE-004를 등록했습니다."
    assert len(issues()) == 4  # 변경 요청 한 건은 한 번만 저장된다


def test_graph_ends_immediately_without_tool_calls():
    before = saved_text()
    graph = build_agent(ScriptedModel(responses=[AIMessage(content="어느 프로젝트인지 알려주세요.")]))
    result = graph.invoke({"messages": [HumanMessage(content="이슈 등록해줘")]})
    assert len(result["messages"]) == 2
    assert saved_text() == before


def test_graph_passes_tool_failure_back_to_model():
    before = saved_text()
    model = ScriptedModel(responses=[
        tool_call("update_issue_status", {"issue_id": "ISSUE-001", "new_status": "DONE"}),
        AIMessage(content="TODO에서 DONE으로 바로 변경할 수 없습니다."),
    ])
    result = build_agent(model).invoke({"messages": [HumanMessage(content="ISSUE-001 완료 처리해줘")]})
    payload = json.loads(result["messages"][2].content)
    assert payload["error"]["code"] == "INVALID_TRANSITION"
    assert saved_text() == before
