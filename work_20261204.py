# -*- coding: utf-8 -*-

import sys
from operator import add
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph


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


def run(a: float, op: str, b: float):
    if op not in WORKERS:
        print("只支持 + - * /")
        return
    out = graph.invoke({"a": a, "b": b, "op": op})
    print(out["log"][-1], " -> 结果:", out["answer"])


def parse_and_run(text: str):
    """把 "3 + 5" 解析成 (3, '+', 5)。"""
    parts = text.replace("＋", "+").replace("－", "-").replace("×", "*").replace("÷", "/").split()
    if len(parts) != 3:
        print("格式：数字 运算符 数字，例如 3 + 5")
        return
    a, op, b = float(parts[0]), parts[1], float(parts[2])
    run(a, op, b)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        parse_and_run(" ".join(sys.argv[1:]))
    else:
        for a, op, b in [(3, "+", 5), (10, "-", 4), (6, "*", 7), (8, "/", 2), (5, "/", 0)]:
            run(a, op, b)
