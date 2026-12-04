# -*- coding: utf-8 -*-

import sys
from operator import add
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.graph.message import MessagesState
from langgraph.checkpoint.memory import InMemorySaver

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


class CalcState(TypedDict, total=False):
    a: float                 
    b: float                 
    op: str                  
    answer: float            
    log: Annotated[list[str], add]   # 记录哪个子 agent 干的活



#四个子 Agent：每个只做一种运算



def add_node(state: CalcState):
    """加法子 agent"""
    r = state["a"] + state["b"]
    return {"answer": r, "log": [f"[加法Agent] {state['a']} + {state['b']} = {r}"]}


def sub_node(state: CalcState):
    """减法子 agent"""
    r = state["a"] - state["b"]
    return {"answer": r, "log": [f"[减法Agent] {state['a']} - {state['b']} = {r}"]}


def mul_node(state: CalcState):
    """乘法子 agent"""
    r = state["a"] * state["b"]
    return {"answer": r, "log": [f"[乘法Agent] {state['a']} * {state['b']} = {r}"]}


def div_node(state: CalcState):
    """除法子 agent（处理除零）"""
    if state["b"] == 0:
        return {"answer": None, "log": ["[除法Agent] 除数不能为 0"]}
    r = state["a"] / state["b"]
    return {"answer": r, "log": [f"[除法Agent] {state['a']} / {state['b']} = {r}"]}


def make_worker(func):
    """把一个运算函数包装成一个独立的子图（test5 的子图写法）。"""
    g = StateGraph(CalcState)
    g.add_node("calc", func)
    g.add_edge(START, "calc")
    g.add_edge("calc", END)
    return g.compile()


# 运算符 -> (主图里的节点名, 子 agent)
WORKERS = {
    "+": ("add_agent", make_worker(add_node)),
    "-": ("sub_agent", make_worker(sub_node)),
    "*": ("mul_agent", make_worker(mul_node)),
    "/": ("div_agent", make_worker(div_node)),
}


# 主 Agent：根据 op 把任务分给对应子 agent

master = StateGraph(CalcState)

for op, (name, sub_graph) in WORKERS.items():
    master.add_node(name, sub_graph)          # 子图直接当节点（test5）

# 条件边：路由函数返回节点名（test6 / test9 的写法）
master.add_conditional_edges(
    START,
    lambda state: WORKERS[state["op"]][0],
    [name for name, _ in WORKERS.values()],
)

for name, _ in WORKERS.values():
    master.add_edge(name, END)

graph = master.compile()



# 5.1 大模型
llm = ChatOllama(model="qwen3.5:9b", base_url="http://192.168.1.105:11434")


# 5.2 用 BaseModel + Field 描述“要模型返回什么”
class CalcRequest(BaseModel):
    a: float = Field(description="左操作数，例如 3")
    b: float = Field(description="右操作数，例如 5")
    op: str = Field(description="运算符，只能是 + - * / 之一")


# 5.3 用 @tool 把“调用主从图做计算”包装成一个工具
@tool(args_schema=CalcRequest)
def calculator(a: float, b: float, op: str) -> str:
    """计算两个数的四则运算，op 取 + - * /。"""
    out = graph.invoke({"a": a, "b": b, "op": op})
    return f"{out['log'][-1]} -> 结果: {out['answer']}"


# 5.3 工具列表（test9 的写法）
tool_list = [calculator]

# 5.4 提示词（ChatPromptTemplate + MessagesPlaceholder，和 test9 一致）
agent_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个算术助手：需要计算时调用 calculator 工具，"
               "参数 a=左操作数，b=右操作数，op 取 + - * /。"),
    MessagesPlaceholder(variable_name="messages"),
])

# 5.5 test9 的模型绑定方式：模型绑工具 + 工具节点 + 条件边循环
model_with_tools = llm.bind_tools(tool_list)
tool_node = ToolNode(tools=tool_list)


def chatbot(state: MessagesState):
    """模型节点：把对话交给绑定了工具的模型。"""
    chain = agent_prompt | model_with_tools
    return {"messages": [chain.invoke(state["messages"])]}


def continue_to_tool(state: MessagesState):
    """有 tool_calls 就去执行工具，否则结束。"""
    if state["messages"][-1].tool_calls:
        return "tool_node"
    return END


agent_builder = StateGraph(MessagesState)
agent_builder.add_node("chatbot", chatbot)
agent_builder.add_node("tool_node", tool_node)
agent_builder.add_edge(START, "chatbot")
agent_builder.add_conditional_edges("chatbot", continue_to_tool, ["tool_node", END])
agent_builder.add_edge("tool_node", "chatbot")

agent = agent_builder.compile(checkpointer=InMemorySaver())


def ask(question: str, thread_id: str = "calc"):
    """把问题交给 agent，由模型决定是否调用 calculator。失败返回 None。"""
    try:
        out = agent.invoke({"messages": [("user", question)]},
                           config={"configurable": {"thread_id": thread_id}})
        print(out["messages"][-1].content)
        return True
    except Exception as e:
        print("[提示] 大模型不可用，改用本地解析：", type(e).__name__)
        return None


def run(a: float, op: str, b: float):
    if op not in WORKERS:
        print("只支持 + - * /")
        return
    out = graph.invoke({"a": a, "b": b, "op": op})
    print(out["log"][-1], " -> 结果:", out["answer"])


def parse_and_run(text: str):
    """把 "3 + 5" / "3 加 5" 解析成 (3, '+', 5)。"""
    t = (text.replace("＋", "+").replace("－", "-")
             .replace("×", "*").replace("÷", "/")
             .replace("除以", " / ").replace("加", " + ")
             .replace("减", " - ").replace("乘", " * ").replace("除", " / "))
    parts = t.split()
    if len(parts) != 3:
        print("格式：数字 运算符 数字，例如 3 + 5")
        return
    try:
        a, op, b = float(parts[0]), parts[1], float(parts[2])
    except ValueError:
        print("看不懂这个表达式，试试：3 + 5")
        return
    run(a, op, b)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        if text.lower().startswith("ask "):          # 强制走大模型
            if ask(text[4:].strip()) is None:
                print("（大模型没连上，可先用本地格式：3 + 5）")
        elif any(ch in text for ch in "+-*/×÷加减乘除"):
            parse_and_run(text)                      # 本地解析（不走大模型）
        elif ask(text) is None:
            parse_and_run(text)                      # 大模型不可用时再兜底
    else:
        for a, op, b in [(3, "+", 5), (10, "-", 4), (6, "*", 7), (8, "/", 2), (5, "/", 0)]:
            run(a, op, b)
