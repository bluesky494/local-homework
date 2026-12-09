# -*- coding: utf-8 -*-
"""
整体架构：
    用户问题
      → 主智能体 master_agent（create_agent，工具：todo_write / task）
          ├─ todo_write：维护任务列表（pending / in_progress / completed）
          └─ task：把当前 in_progress 的任务派给从智能体，只取回最终文字
                → 从智能体 worker_agent（create_agent，工具：get_weather / calculate）
      → 主智能体汇总最终答案
"""

import os
from typing import Literal, NotRequired

from langchain.agents import create_agent
from langchain.agents.middleware.types import AgentState
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command
from pydantic import BaseModel, Field

# =============================================================================
# 一、模型
# =============================================================================
BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://192.168.1.57:11434")

model = ChatOllama(
    model="qwen3.5:9b",
    base_url=BASE_URL,
    client_kwargs={"timeout": 120},   # 单次模型调用最多等 120 秒
)

# =============================================================================
# 二、从智能体用的两个工具（查天气 / 算术）
# =============================================================================
@tool
def get_weather(city: str) -> str:
    """查询指定城市的当前天气。"""
    data = {
        "北京": "晴，18°C，北风 2 级",
        "上海": "多云，22°C，东风 3 级",
        "广州": "小雨，26°C，南风 2 级",
    }
    return data.get(city, f"{city}：晴，20°C")


@tool
def calculate(expression: str) -> str:
    """计算只含数字和 + - * / 括号的算术表达式。"""
    allowed = set("0123456789+-*/(). ")
    if not expression or any(ch not in allowed for ch in expression):
        return "无法计算：表达式只允许数字和 + - * / 括号"
    return str(eval(expression, {"__builtins__": {}}, {}))


# =============================================================================
# 三、从智能体（worker）：create_agent
# =============================================================================
SUB_SYSTEM = ("你是从智能体。完成交给你的这一项任务后，必须用简短中文写出最终答案，"
              "不要只调用工具就结束。你不能再派发任务。")

worker_agent = create_agent(
    model=model,
    tools=[get_weather, calculate],
    system_prompt=SUB_SYSTEM,
)

# =============================================================================
# 四、任务列表的数据结构与校验
# =============================================================================
PENDING = "pending"
RUNNING = "in_progress"
DONE = "completed"
STATUS_ALIAS = {
    "pending": PENDING, "in_progress": RUNNING, "completed": DONE,
    "未进行": PENDING, "正在进行": RUNNING, "完成": DONE,
}


class Todo(BaseModel):
    """一条任务。模型每次提交整份列表，并自己填写状态。"""

    content: str = Field(description="任务内容")
    status: Literal["pending", "in_progress", "completed", "未进行", "正在进行", "完成"] = Field(
        description="pending 未进行，in_progress 正在进行，completed 完成"
    )


def validate_todos(todos: list) -> list[dict]:
    """整表替换，最多 20 条，同时只能有一个 in_progress。"""
    if not isinstance(todos, list):
        raise ValueError("todos must be a list")
    if len(todos) > 20:
        raise ValueError("Max 20 todos allowed")

    validated, in_progress_count = [], 0
    for index, todo in enumerate(todos):
        if isinstance(todo, Todo):
            todo = todo.model_dump()
        if not isinstance(todo, dict):
            raise ValueError(f"todos[{index}] must be an object")
        content = str(todo.get("content", "")).strip()
        status = STATUS_ALIAS.get(str(todo.get("status", PENDING)).strip(), "")
        if not content:
            raise ValueError(f"todos[{index}] requires content")
        if not status:
            raise ValueError(f"todos[{index}] has invalid status '{todo.get('status')}'")
        if status == RUNNING:
            in_progress_count += 1
        validated.append({"content": content, "status": status})

    if in_progress_count > 1:
        raise ValueError("Only one todo can be in_progress at a time")
    return validated


def render_todos(todos: list[dict]) -> str:
    """把任务列表画成勾选框文本，供提示词和终端展示。"""
    if not todos:
        return "No todos."
    lines = []
    for todo in todos:
        marker = {PENDING: "[ ]", RUNNING: "[>]", DONE: "[x]"}[todo["status"]]
        lines.append(f"{marker} {todo['content']}")
    done = sum(todo["status"] == DONE for todo in todos)
    lines.append(f"\n({done}/{len(todos)} completed)")
    return "\n".join(lines)


def _reply(text: str, tool_call_id: str, **state_update) -> Command:
    """工具的统一返回：一条 ToolMessage + 可选的状态更新。"""
    update = {"messages": [ToolMessage(content=text, tool_call_id=tool_call_id)], **state_update}
    return Command(update=update)


# =============================================================================
# 五、主智能体用的两个工具
# =============================================================================
@tool
def todo_write(todos: list[Todo], runtime: ToolRuntime) -> Command:
    """提交完整任务列表并更新每项状态。根据最新执行结果改写整表，不要只改一条。"""
    tool_call_id = runtime.tool_call_id or ""
    try:
        validated = validate_todos(todos)
    except ValueError as exc:
        return _reply(f"Error: {exc}", tool_call_id)
    return _reply(render_todos(validated), tool_call_id, todos=validated)


def _final_text(messages: list) -> str:
    """从智能体内部的工具过程不要，只取最后一条有内容的、没有工具调用的 AI 回复；
    如果模型没有给出文字结论，就用最后几条工具结果兜底。"""
    for message in reversed(messages):
        if getattr(message, "tool_calls", None):
            continue
        if getattr(message, "type", "") == "ai":
            content = message.content
            text = content if isinstance(content, str) else str(content)
            if text.strip():
                return text

    tool_texts = [
        str(getattr(m, "content", "")).strip()
        for m in messages
        if getattr(m, "type", "") == "tool" and str(getattr(m, "content", "")).strip()
    ]
    if tool_texts:
        return "；".join(tool_texts[-3:])
    return "(no summary)"


@tool
def task(prompt: str, runtime: ToolRuntime) -> Command:
    """用全新对话启动从智能体，只把最终文字交回主对话。从智能体不能再调用 task。"""
    tool_call_id = runtime.tool_call_id or ""
    if not prompt.strip():
        return _reply("Error: prompt is required", tool_call_id)

    # 只允许执行“正在进行”的那一项任务
    todos = list(runtime.state.get("todos") or [])
    running = [item for item in todos if item["status"] == RUNNING]
    if len(running) != 1:
        if not running:
            return _reply("没有 in_progress 的任务。请先用 todo_write 把一项标为 in_progress。", tool_call_id)
        return _reply("in_progress 的任务超过一个，无法执行。", tool_call_id)

    print("\n[Subagent started]")
    result = worker_agent.invoke(
        {"messages": [HumanMessage(content=prompt)]},
        config={"recursion_limit": 60},
    )
    for message in result["messages"]:
        for call in getattr(message, "tool_calls", None) or []:
            print(f"  [sub] {call['name']}: {call['args']}")
    print("[Subagent done]")

    return _reply(_final_text(result["messages"]), tool_call_id)


# =============================================================================
# 六、主智能体的状态与提示词
# =============================================================================
class DuoState(AgentState):
    """在默认 messages 之外，额外保存任务列表。"""

    todos: NotRequired[list[dict]]


MASTER_PROMPT = """你是主智能体，自己不查天气、不算数。
用 todo_write 维护任务列表。每次调用都提交完整列表，每一项包含 content 和 status。
status 只能是 pending（未进行）、in_progress（正在进行）、completed（完成）。
同时只能有一个 in_progress。列表最多 20 项。
用 task 把当前 in_progress 的任务派给从智能体。从智能体有一份全新对话，只能查天气和做算术，不能再调用 task，也不能改任务列表。你只能看到它的最终文字，看不到它的工具过程。

规则：
- 多步任务开始前，先 todo_write。一项设为 in_progress，其余设为 pending。
- 然后调用 task。prompt 必须自包含：从智能体看不到主对话，前面已经得到的数字要写进 prompt。
- 看到最终文字后，再 todo_write 提交整表。结果足够就改为 completed，并把下一项改为 in_progress；结果不够就改回 pending。
- 一次回复里只调用一个工具。
- 全部 completed 后，用中文汇总最终答案，不要再调用任何工具（包括 task 和 todo_write）。
- 如果 todo_write 返回的列表全部是 [x]，下一步必须直接回答，不要再派发任务。
"""

# =============================================================================
# 七、主智能体（master）：create_agent，只挂 todo_write 和 task
# =============================================================================
master_agent = create_agent(
    model=model,
    tools=[todo_write, task],
    system_prompt=MASTER_PROMPT,
    state_schema=DuoState,
    checkpointer=InMemorySaver(),
)


# =============================================================================
# 八、终端展示
# =============================================================================
def _show(message) -> None:
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        for call in tool_calls:
            print(f"  -> {call['name']}({call['args']})")
        return
    if getattr(message, "type", "") == "tool":
        print(f"  <- {message.name}: {message.content}")
        return
    print(f"  {message.content}")


if __name__ == "__main__":
    question = "北京今天天气怎么样？如果气温是数字，再帮我算气温乘以 2 是多少。"

    for event in master_agent.stream(
        {"messages": [HumanMessage(content=question)], "todos": []},
        stream_mode="updates",
        config={"configurable": {"thread_id": "demo"}},
    ):
        for node, update in event.items():
            print(f"\n[{node}]")
            if isinstance(update, dict) and update.get("todos"):
                print(render_todos(update["todos"]))
            messages = (update or {}).get("messages") if isinstance(update, dict) else None
            if messages:
                _show(messages[-1])
