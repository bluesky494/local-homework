import os
import sys
from pathlib import Path
from typing import TypedDict

from langchain.tools import tool
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field


test_dir = Path(__file__).resolve().parent.parent / "20261201"
sys.path.insert(0, str(test_dir))
from bash_tool import (  # type: ignore[import-not-found]  # noqa: E402
    evaluate_from_args,
    execute_from_args,
    run_bash_command,
    set_allowed_root,
)


model = ChatOllama(
    model="qwen3.5:9b",
    base_url="http://192.168.1.57:11434",
)
set_allowed_root(os.getcwd())


class GetWeatherInput(BaseModel):
    city: str = Field(description="城市名称")


class AddInput(BaseModel):
    a: int = Field(description="第一个数")
    b: int = Field(description="第二个数")


@tool(args_schema=GetWeatherInput)
def get_weather(city: str) -> str:
    """获取城市天气"""
    return f"The weather in {city} is sunny."


@tool(args_schema=AddInput)
def add(a: int, b: int) -> int:
    """相加"""
    return a + b


def run_tool(tool_name: str, parameters: dict) -> str:
    if tool_name == "get_weather":
        result = get_weather.invoke(parameters)
        return f"The weather in {parameters['city']} is {result}"
    if tool_name == "add":
        result = add.invoke(parameters)
        return f"The result of adding {parameters['a']} and {parameters['b']} is {result}"
    if tool_name == "run_bash_command":
        evaluation = evaluate_from_args(parameters)
        if evaluation.action == "ask":
            print("需要确认后才会执行")
            print(f"命令: {evaluation.command}")
            print(f"原因: {evaluation.reason}")
            answer = input("允许执行? [y/N] ").strip().lower()
            if answer == "y":
                result = execute_from_args(parameters, user_approved=True)
            else:
                result = "Error: 用户拒绝执行该命令。"
        else:
            result = execute_from_args(parameters, user_approved=False)
        command = parameters.get("command", "")
        return f"The result of running the command {command} is {result}"
    return "工具不存在"


model_with_tools = model.bind_tools([get_weather, add, run_bash_command])


class State(TypedDict):
    messages: list


def agent_node(state: State) -> State:
    system_prompt = (
        "你是一个 coding agent，当前工作目录是 "
        f"{os.getcwd()}。"
        "需要查看或修改文件时，调用 run_bash_command。"
        "只读命令会直接执行，写入、删除和网络命令需要用户确认。"
    )
    messages = [SystemMessage(content=system_prompt), *state["messages"]]
    response = model_with_tools.invoke(messages)
    return {"messages": state["messages"] + [response]}


def tools_node(state: State) -> State:
    messages = state["messages"].copy()
    for tool_call in messages[-1].tool_calls:
        tool_name = tool_call["name"]
        parameters = tool_call["args"]
        print(tool_call)
        result = run_tool(tool_name, parameters)
        messages.append(ToolMessage(content=result, tool_call_id=tool_call["id"]))
    return {"messages": messages}


def cond_edge(state: State) -> str:
    last_message = state["messages"][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"
    return END


graph_builder = StateGraph(State)
graph_builder.add_node("agent", agent_node)
graph_builder.add_node("tools", tools_node)
graph_builder.add_edge(START, "agent")
graph_builder.add_conditional_edges(
    "agent",
    cond_edge,
    {"tools": "tools", END: END},
)
graph_builder.add_edge("tools", "agent")

graph = graph_builder.compile()


def main():
    messages = []
    while True:
        user_input = input("请输入你的问题（输入 exit 退出）: ")
        if user_input == "exit":
            break

        messages.append(HumanMessage(content=user_input))
        result = graph.invoke({"messages": messages})
        messages = result["messages"]
        print(messages[-1].content)


if __name__ == "__main__":
    main()
