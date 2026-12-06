# -*- coding: utf-8 -*-
"""
结构：
    START → plan（主 Agent 定计划）
              ├─ add / sub / mul / div / err（子 Agent，各自是子图）
              │        ↓
              └──── check（校验工具，独立复核子 Agent 的结果）
                        ├─ 结果一致 → END
                        └─ 结果异常/不一致 → 回到 plan 重写，再执行一遍


"""

import sys
from operator import add
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

MAX_ATTEMPTS = 2          # 最多重写几次，防止死循环


# =============================================================================
# 一、状态：主图与子图共用
# =============================================================================
class CalcState(TypedDict, total=False):
    a: float
    b: float
    op: str
    answer: Any
    status: str                      # "" / "need_rewrite" / "ok"
    attempts: int
    inject_bug: bool                 # 演示用：故意让子 Agent 算错
    overwritten: Annotated[list[str], add]   # 覆写记录
    log: Annotated[list[str], add]           # 执行日志


# =============================================================================
# 二、四个运算子 Agent + 一个错误提示子 Agent
# =============================================================================
def add_node(s: CalcState):
    r = s["a"] + s["b"]
    return {"answer": r, "log": [f"[加法Agent] {s['a']} + {s['b']} = {r}"]}


def sub_node(s: CalcState):
    r = s["a"] - s["b"]
    return {"answer": r, "log": [f"[减法Agent] {s['a']} - {s['b']} = {r}"]}


def mul_node(s: CalcState):
    r = s["a"] * s["b"]
    if s.get("inject_bug"):
        r += 1                      # 故意算错，用来演示覆写
    return {"answer": r, "log": [f"[乘法Agent] {s['a']} * {s['b']} = {r}"]}


def div_node(s: CalcState):
    if s["b"] == 0:
        return {"answer": None, "log": ["[除法Agent] 除数不能为 0"]}
    r = s["a"] / s["b"]
    return {"answer": r, "log": [f"[除法Agent] {s['a']} / {s['b']} = {r}"]}


def err_node(s: CalcState):
    """重写后走这里：输出可读的错误提示。"""
    msg = f"无法计算：{s['a']} / {s['b']}（除数为 0）"
    return {"answer": msg, "log": [f"[错误Agent] {msg}"]}


def make_worker(func):
    """把一个函数包装成独立子图，再包成主图可用的节点。

    注意：子图直接当节点时，返回的 state 会包含父图已有的 log，
    再被 add 合并一次就会重复。这里只传必要字段、只回传本次结果。
    """
    g = StateGraph(CalcState)
    g.add_node("calc", func)
    g.add_edge(START, "calc")
    g.add_edge("calc", END)
    sub = g.compile()

    def node(state: CalcState):
        out = sub.invoke({
            "a": state["a"],
            "b": state["b"],
            "op": state["op"],
            "inject_bug": state.get("inject_bug", False),
        })
        return {"answer": out.get("answer"), "log": out.get("log", [])}

    return node


WORKERS = {
    "+": ("add_agent", make_worker(add_node)),
    "-": ("sub_agent", make_worker(sub_node)),
    "*": ("mul_agent", make_worker(mul_node)),
    "/": ("div_agent", make_worker(div_node)),
    "err": ("err_agent", make_worker(err_node)),
}


# =============================================================================
# 三、主 Agent：定计划 / 重写计划
# =============================================================================
def plan(state: CalcState):
    """第一次进来只记录计划；需要重写时，把 op 改成 err。"""
    if state.get("status") == "need_rewrite":
        attempts = state.get("attempts", 0)
        if attempts >= MAX_ATTEMPTS:
            return {"status": "ok", "log": ["[主Agent] 重写次数用尽，保留当前结果"]}
        return {
            "op": "err",
            "attempts": attempts + 1,
            "status": "planned",
            "overwritten": [f"[重写] 原来 op={state['op']}，改为错误提示"],
            "log": ["[主Agent] 根据校验结果重写计划 → err_agent"],
        }
    return {"attempts": 0, "status": "planned",
            "log": [f"[主Agent] 计划：{state['a']} {state['op']} {state['b']}"]}


# =============================================================================
# 四、校验工具：独立重算，发现不一致就覆写
# =============================================================================
def check(state: CalcState):
    a, b, op = state["a"], state["b"], state["op"]
    expect = {"+": a + b, "-": a - b, "*": a * b}.get(op)
    if op == "/":
        expect = None if b == 0 else a / b

    answer = state.get("answer")

    # 子 Agent 没能算出结果 → 交给主 Agent 重写
    if answer is None or (isinstance(answer, float) and answer != answer):
        return {"status": "need_rewrite", "log": ["[校验] 结果无效，需要重写"]}

    # err_agent 返回的是字符串提示 → 直接通过
    if isinstance(answer, str):
        return {"status": "ok", "log": ["[校验] 错误提示有效"]}

    # 数字结果：独立重算比对，不一致就覆写
    if expect is not None and abs(float(answer) - float(expect)) > 1e-9:
        return {
            "status": "ok",
            "answer": expect,
            "overwritten": [f"[覆写] 子Agent 结果 {answer} → 正确值 {expect}"],
            "log": [f"[校验] 发现偏差，覆写为 {expect}"],
        }

    return {"status": "ok", "log": ["[校验] 结果一致"]}


def route_after_check(state: CalcState):
    return END if state.get("status") == "ok" else "plan"


# =============================================================================
# 五、搭主图：plan → 子 Agent → check →（重写回 plan / 结束）
# =============================================================================
master = StateGraph(CalcState)
master.add_node("plan", plan)

for op, (name, sub) in WORKERS.items():
    master.add_node(name, sub)

master.add_edge(START, "plan")
master.add_conditional_edges(
    "plan",
    lambda s: WORKERS[s["op"]][0],
    [name for name, _ in WORKERS.values()],
)
for name, _ in WORKERS.values():
    master.add_edge(name, "check")

master.add_node("check", check)
master.add_conditional_edges("check", route_after_check, ["plan", END])

graph = master.compile()


# =============================================================================
# 六、入口
# =============================================================================
def run(a: float, op: str, b: float, inject_bug: bool = False):
    init = {"a": a, "b": b, "op": op, "inject_bug": inject_bug}
    out = graph.invoke(init)

    print("-" * 55)
    for line in out.get("log", []):
        print(line)
    for line in out.get("overwritten", []):
        print(line)
    print(f"最终答案：{out.get('answer')}")


def parse(text: str):
    t = (text.replace("＋", "+").replace("－", "-").replace("×", "*").replace("÷", "/")
             .replace("除以", " / ").replace("加", " + ").replace("减", " - ")
             .replace("乘", " * ").replace("除", " / "))
    parts = t.split()
    if len(parts) != 3:
        print("格式：数字 运算符 数字，例如 10 / 0")
        return None
    try:
        return float(parts[0]), parts[1], float(parts[2])
    except ValueError:
        print("看不懂这个表达式")
        return None


if __name__ == "__main__":
    args = sys.argv[1:]
    bug = "--bug" in args
    args = [x for x in args if x != "--bug"]

    if args:
        parsed = parse(" ".join(args))
        if parsed:
            run(*parsed, inject_bug=bug)
    else:
        run(3, "+", 5)
        run(10, "-", 4)
        run(6, "*", 7)
        run(8, "/", 2)
        run(5, "/", 0)          # 触发重写
        run(6, "*", 7, inject_bug=True)   # 触发覆写
