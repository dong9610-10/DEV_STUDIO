import os

from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from tools import DOMAIN_TOOLS

SYSTEM_PROMPT = (
    "한국어로 답변하세요. 데이터 조회·계산·변경 요청은 해당 도구를 사용하세요. "
    "ID나 필수 입력이 빠지면 확인 질문을 하세요. 명시적으로 입력한 ID나 값을 임의로 "
    "바꾸지 마세요. 요청한 변경 도구는 한 번만 호출하세요. "
    "실행 결과를 받으면 답하고, 실패한 도구를 같은 입력으로 반복하지 마세요. "
    "변경 도구가 실패하면 값을 바꾸거나 중간 단계를 대신 실행하지 말고 실패 이유만 보고하세요."
)

DEFAULT_MODEL = "gpt-4o-mini"


def build_agent(model=None):
    # 1. 도메인 함수를 Tool로 등록하고 모델에 연결한다.
    #    함수의 docstring과 타입 힌트가 모델이 읽는 도구 설명이 된다.
    tools = [tool(function) for function in DOMAIN_TOOLS]
    if model is None:
        # 모델 이름은 .env의 OPENAI_MODEL로 바꿀 수 있다.
        # 한 번에 도구 하나만 호출하게 해서 변경 요청이 중복 저장되지 않게 한다.
        model = ChatOpenAI(model=os.getenv("OPENAI_MODEL", DEFAULT_MODEL))
        model_with_tools = model.bind_tools(tools, parallel_tool_calls=False)
    else:
        model_with_tools = model.bind_tools(tools)

    # 2. 모델 노드: 시스템 프롬프트를 맨 앞에 붙여 모델을 호출한다.
    #    반환한 메시지는 MessagesState가 기존 대화 뒤에 이어 붙인다.
    def call_model(state: MessagesState):
        messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        return {"messages": [model_with_tools.invoke(messages)]}

    # 3. 분기: 마지막 AI 응답에 tool_calls가 있으면 도구로, 없으면 종료한다.
    def route_after_model(state: MessagesState):
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return "tools"
        return END

    # 4. START → 모델 → (도구 → 모델 반복) → END
    builder = StateGraph(MessagesState)
    builder.add_node("model", call_model)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", route_after_model, ["tools", END])
    builder.add_edge("tools", "model")
    return builder.compile()
