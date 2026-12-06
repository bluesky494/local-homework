# -*- coding: utf-8 -*-
"""
流程（对应流程图）：
    用户问题
      → 意图/权限校验
      → Schema 检索
      → SQL 生成
      → 多层 SQL 校验 ──失败──► 回到 SQL 生成（最多重试 2 次）
      → EXPLAIN + 执行
      → 结果校验 ──空/异常──► 自然语言回答
                  └──失败──► 回到 SQL 生成
      → 自然语言回答

"""

import sqlite3
import sys
from operator import add
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

MAX_RETRY = 2          # SQL 生成最多重试次数

SCHEMA_TEXT = """表 products（商品表）
字段：
  id       INTEGER  商品编号
  name     TEXT     商品名称
  category TEXT     分类（饮料 / 零食 / 日用品）
  price    REAL     单价（元）
  stock    INTEGER  库存数量"""


# =============================================================================
# 一、演示数据库（内存 SQLite，启动时建表 + 插数据）
# =============================================================================
def build_db():
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute("""CREATE TABLE products (
        id INTEGER PRIMARY KEY,
        name TEXT,
        category TEXT,
        price REAL,
        stock INTEGER)""")
    conn.executemany("INSERT INTO products VALUES (?,?,?,?,?)", [
        (1, "无糖可乐", "饮料", 2.5, 120),
        (2, "东方树叶", "饮料", 5.0, 60),
        (3, "乐事原味薯片", "零食", 2.8, 45),
        (4, "奥利奥饼干", "零食", 4.9, 30),
        (5, "百事可乐", "饮料", 1.8, 8),
        (6, "抽纸", "日用品", 12.0, 25),
        (7, "农夫山泉", "饮料", 1.2, 3),
        (8, "雪碧", "饮料", 2.5, 15),
    ])
    conn.commit()
    return conn


DB = build_db()


# =============================================================================
# 二、状态
# =============================================================================
class SQLState(TypedDict, total=False):
    question: str            # 用户问题
    allowed: bool            # 意图/权限是否通过
    schema: str              # 检索到的表结构
    sql: str                 # 生成的 SQL
    valid: bool              # SQL 校验是否通过
    error: str               # 执行错误
    rows: Any                # 查询结果（列名 + 数据）
    answer: str              # 自然语言回答
    attempts: int            # 已重试次数
    log: Annotated[list[str], add]


# =============================================================================
# 三、各节点
# =============================================================================
BAD_WORDS = ("删", "清空", "修改", "插入", "改掉",
             "drop", "delete", "update", "insert", "alter")


def intent_check(state: SQLState):
    """意图/权限校验：只允许查询，拒绝增删改。"""
    q = state["question"].lower()
    if any(w in q for w in BAD_WORDS):
        return {"allowed": False, "log": ["[意图校验] 拒绝：只允许 SELECT 查询"]}
    return {"allowed": True, "log": ["[意图校验] 通过"]}


def schema_search(state: SQLState):
    """Schema 检索：这里直接返回固定表结构（真实项目可查元数据表）。"""
    return {"schema": SCHEMA_TEXT, "log": ["[Schema] 已找到 products 表"]}


def pick_sql(question: str) -> str:
    """简易“SQL 生成”：按关键词套模板（真实项目这里换成大模型）。"""
    q = question
    if any(w in q for w in ("多少", "几个", "数量", "总数")):
        return "SELECT COUNT(*) AS 商品数量 FROM products"
    if any(w in q for w in ("最贵", "价格最高", "最贵的")):
        return "SELECT name, price FROM products ORDER BY price DESC LIMIT 3"
    if any(w in q for w in ("库存不足", "缺货", "快没了", "库存少")):
        return "SELECT name, stock FROM products WHERE stock < 10 ORDER BY stock"
    if "饮料" in q:
        return "SELECT name, price FROM products WHERE category = '饮料'"
    if "零食" in q:
        return "SELECT name, price FROM products WHERE category = '零食'"
    if "日用品" in q:
        return "SELECT name, price FROM products WHERE category = '日用品'"
    return "SELECT id, name, category, price, stock FROM products LIMIT 10"


def generate_sql(state: SQLState):
    """SQL 生成：第一次按问题生成，重试时退化为安全的兜底查询。"""
    attempts = state.get("attempts", 0)
    sql = pick_sql(state["question"]) if attempts == 0 else \
        "SELECT name, price, stock FROM products LIMIT 5"
    return {"sql": sql, "attempts": attempts + 1, "log": [f"[SQL生成] {sql}"]}


def validate_sql(state: SQLState):
    """多层 SQL 校验：语法/权限/表名/limit。"""
    sql = state["sql"].strip().rstrip(";")
    low = sql.lower()
    errors = []

    if not low.startswith("select"):
        errors.append("只允许 SELECT")
    for w in ("drop", "delete", "update", "insert", "alter", ";", "--"):
        if w in low:
            errors.append(f"包含非法关键字 {w}")
    if "from products" not in low:
        errors.append("只允许查询 products 表")
    if "limit" not in low:
        sql += " LIMIT 20"          # 自动补 limit，防止全表扫

    return {
        "sql": sql,
        "valid": not errors,
        "error": "; ".join(errors),
        "log": [f"[SQL校验] {'通过' if not errors else '失败: ' + '; '.join(errors)}"],
    }


def explain_and_execute(state: SQLState):
    """EXPLAIN + 执行。"""
    sql = state["sql"]
    try:
        DB.execute("EXPLAIN QUERY PLAN " + sql).fetchall()
        cur = DB.execute(sql)
        cols = [d[0] for d in cur.description]
        data = cur.fetchall()
        return {"rows": {"cols": cols, "data": data}, "error": "",
                "log": ["[执行] EXPLAIN 通过，查询成功"]}
    except Exception as e:
        return {"rows": None, "error": str(e), "log": [f"[执行] 失败：{e}"]}


def check_result(state: SQLState):
    """结果校验：执行失败 / 空结果 / 正常。"""
    if state.get("error"):
        return {"log": ["[结果校验] 执行出错"]}
    if not state["rows"]["data"]:
        return {"log": ["[结果校验] 查询结果为空"]}
    return {"log": ["[结果校验] 有数据"]}


def natural_answer(state: SQLState):
    """自然语言回答。"""
    if not state.get("allowed"):
        return {"answer": "抱歉，只支持查询（SELECT），不能执行增删改。",
                "log": ["[回答] 拒绝非查询请求"]}
    if state.get("error"):
        return {"answer": f"查询失败了：{state['error']}",
                "log": ["[回答] 报告错误"]}

    rows = state.get("rows") or {"cols": [], "data": []}
    if not rows["data"]:
        return {"answer": "没有查询到符合条件的数据。", "log": ["[回答] 空结果"]}

    cols, data = rows["cols"], rows["data"]
    lines = [" | ".join(cols)]
    lines += [" | ".join(str(v) for v in row) for row in data]
    return {"answer": "查询结果如下：\n" + "\n".join(lines),
            "log": ["[回答] 已整理成表格"]}


# =============================================================================
# 四、路由（条件边）
# =============================================================================
def after_intent(state: SQLState):
    return "schema_search" if state.get("allowed") else "natural_answer"


def after_validate(state: SQLState):
    if state.get("valid"):
        return "explain_and_execute"
    return "generate_sql" if state.get("attempts", 0) <= MAX_RETRY else "natural_answer"


def after_check(state: SQLState):
    if state.get("error") and state.get("attempts", 0) <= MAX_RETRY:
        return "generate_sql"
    return "natural_answer"


# =============================================================================
# 五、搭图
# =============================================================================
builder = StateGraph(SQLState)

builder.add_node("intent_check", intent_check)
builder.add_node("schema_search", schema_search)
builder.add_node("generate_sql", generate_sql)
builder.add_node("validate_sql", validate_sql)
builder.add_node("explain_and_execute", explain_and_execute)
builder.add_node("check_result", check_result)
builder.add_node("natural_answer", natural_answer)

builder.add_edge(START, "intent_check")
builder.add_conditional_edges("intent_check", after_intent, ["schema_search", "natural_answer"])
builder.add_edge("schema_search", "generate_sql")
builder.add_edge("generate_sql", "validate_sql")
builder.add_conditional_edges("validate_sql", after_validate,
                              ["explain_and_execute", "generate_sql", "natural_answer"])
builder.add_edge("explain_and_execute", "check_result")
builder.add_conditional_edges("check_result", after_check, ["generate_sql", "natural_answer"])
builder.add_edge("natural_answer", END)

graph = builder.compile()


# =============================================================================
# 六、运行
# =============================================================================
def ask(question: str):
    out = graph.invoke({"question": question, "attempts": 0})
    print("=" * 60)
    print("问题：", question)
    for line in out.get("log", []):
        print("  " + line)
    print("回答：", out.get("answer"))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        ask(" ".join(sys.argv[1:]))
    else:
        for q in [
            "一共有多少商品？",
            "最贵的三个商品是什么？",
            "饮料都有哪些？",
            "库存不足的商品有哪些？",
            "把所有商品删掉",
            "随便列一些商品",
        ]:
            ask(q)
