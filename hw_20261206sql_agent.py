# -*- coding: utf-8 -*-
"""
图书馆图书管理

流程：
    用户问题
      → 意图/权限校验
      → Schema 检索
      → SQL 生成        ← 由 ChatOllama 大模型生成，失败则用模板兜底
      → 多层 SQL 校验 ──失败──► 回到 SQL 生成（最多重试 2 次）
      → EXPLAIN + 执行
      → 结果校验 ──空/异常──► 自然语言回答
                  └──失败──► 回到 SQL 生成
      → 自然语言回答

"""

import re
import sqlite3
import sys
from operator import add
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

MAX_RETRY = 2

model = ChatOllama(
    model="qwen3.5:9b",
    base_url="http://192.168.1.105:11434",
    client_kwargs={"timeout": 30},   # 防止服务器不通时一直等
)

SCHEMA_TEXT = """表 books（图书馆藏书表）
字段：
  id        INTEGER  图书编号
  title     TEXT     书名
  author    TEXT     作者
  category  TEXT     分类（文学 / 科技 / 历史 / 科幻）
  total     INTEGER  馆藏总数
  available INTEGER  当前可借数量
  price     REAL     定价（元）"""

SQL_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "你是 SQLite 的 SQL 生成器。根据下面的表结构，把用户问题转成一条 SELECT 语句。\n"
               "要求：只查询 books 表；只用 SQLite 支持的语法；只输出 SQL 本身，不要解释，不要加代码块。\n\n"
               "示例：\n"
               "问题：价格最贵的书 → SELECT title, price FROM books ORDER BY price DESC LIMIT 3\n"
               "问题：已经借完的书 → SELECT title FROM books WHERE available = 0\n\n"
               "{schema}"),
    ("human", "{question}"),
])


# =============================================================================
# 二、演示数据库（内存 SQLite）
# =============================================================================
def build_db():
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute("""CREATE TABLE books (
        id INTEGER PRIMARY KEY,
        title TEXT,
        author TEXT,
        category TEXT,
        total INTEGER,
        available INTEGER,
        price REAL)""")
    conn.executemany("INSERT INTO books VALUES (?,?,?,?,?,?,?)", [
        (1, "三体", "刘慈欣", "科幻", 5, 2, 45.0),
        (2, "活着", "余华", "文学", 3, 1, 28.0),
        (3, "百年孤独", "马尔克斯", "文学", 2, 2, 39.5),
        (4, "Python编程", "李刚", "科技", 4, 3, 59.0),
        (5, "明朝那些事儿", "当年明月", "历史", 6, 0, 32.0),
        (6, "解忧杂货店", "东野圭吾", "文学", 3, 3, 25.0),
        (7, "算法导论", "科曼", "科技", 2, 1, 88.0),
        (8, "人类简史", "赫拉利", "历史", 3, 2, 42.0),
    ])
    conn.commit()
    return conn


DB = build_db()


# =============================================================================
# 三、状态
# =============================================================================
class SQLState(TypedDict, total=False):
    question: str
    allowed: bool
    schema: str
    sql: str
    valid: bool
    error: str
    rows: Any
    answer: str
    attempts: int
    log: Annotated[list[str], add]


# =============================================================================
# 四、节点
# =============================================================================
BAD_WORDS = ("删", "清空", "修改", "插入", "改掉",
             "drop", "delete", "update", "insert", "alter")


def intent_check(state: SQLState):
    """意图/权限校验：只允许查询。"""
    q = state["question"].lower()
    if any(w in q for w in BAD_WORDS):
        return {"allowed": False, "log": ["[意图校验] 拒绝：只允许 SELECT 查询"]}
    return {"allowed": True, "log": ["[意图校验] 通过"]}


def schema_search(state: SQLState):
    """Schema 检索：返回 books 表结构。"""
    return {"schema": SCHEMA_TEXT, "log": ["[Schema] 已找到 books 表"]}


def clean_sql(text: str) -> str:
    """从模型输出里提取 SQL：去掉代码块、取第一句 SELECT。"""
    text = text.strip()
    text = re.sub(r"```(?:sql)?", "", text, flags=re.I).replace("```", "")
    m = re.search(r"select\b.*", text, flags=re.I | re.S)
    if not m:
        return ""
    sql = m.group(0).strip()
    return sql.split(";")[0].strip()


def pick_sql(question: str) -> str:
    """模板兜底：大模型不可用，或生成的 SQL 没通过校验时使用。"""
    q = question
    if any(w in q for w in ("最贵", "价格最高", "最贵的")):
        return "SELECT title, price FROM books ORDER BY price DESC LIMIT 3"
    if any(w in q for w in ("多少", "几本", "数量", "总数")):
        return "SELECT COUNT(*) AS 图书数量 FROM books"
    if any(w in q for w in ("借完", "借光", "没有库存")):
        return "SELECT title FROM books WHERE available = 0"
    if any(w in q for w in ("可借", "不足")):
        return "SELECT title, available FROM books WHERE available <= 1 ORDER BY available"
    for cat in ("文学", "科技", "历史", "科幻"):
        if cat in q:
            return f"SELECT title, author, price FROM books WHERE category = '{cat}'"
    for author in ("刘慈欣", "余华", "东野圭吾", "科曼", "赫拉利", "李刚"):
        if author in q:
            return f"SELECT title, category, price FROM books WHERE author = '{author}'"
    return "SELECT id, title, author, category, available, price FROM books LIMIT 10"


def generate_sql(state: SQLState):
    """SQL 生成：第一次让大模型写；重试或失败时用模板。"""
    attempts = state.get("attempts", 0)
    sql, source = "", ""

    if attempts == 0:
        try:
            resp = (SQL_PROMPT | model).invoke({
                "schema": state["schema"],
                "question": state["question"],
            })
            sql = clean_sql(resp.content)
            source = "大模型"
        except Exception as e:
            source = f"大模型不可用({type(e).__name__})"

    if not sql:
        sql = pick_sql(state["question"])
        source = source or "模板"

    return {"sql": sql, "attempts": attempts + 1,
            "log": [f"[SQL生成/{source}] {sql}"]}


def validate_sql(state: SQLState):
    """多层校验：只读、只查 books、自动补 LIMIT。"""
    sql = state["sql"].strip().rstrip(";")
    low = sql.lower()
    errors = []

    if not low.startswith("select"):
        errors.append("只允许 SELECT")
    for w in ("drop", "delete", "update", "insert", "alter", "--"):
        if w in low:
            errors.append(f"包含非法关键字 {w}")
    if "from books" not in low:
        errors.append("只允许查询 books 表")
    if "limit" not in low:
        sql += " LIMIT 20"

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
    """结果校验：错误 / 空 / 正常。"""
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
        return {"answer": f"查询失败了：{state['error']}", "log": ["[回答] 报告错误"]}

    rows = state.get("rows") or {"cols": [], "data": []}
    if not rows["data"]:
        return {"answer": "没有查询到符合条件的数据。", "log": ["[回答] 空结果"]}

    cols, data = rows["cols"], rows["data"]
    lines = [" | ".join(cols)]
    lines += [" | ".join(str(v) for v in row) for row in data]
    return {"answer": "查询结果如下：\n" + "\n".join(lines),
            "log": ["[回答] 已整理成表格"]}


# =============================================================================
# 五、路由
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
# 六、搭图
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
# 七、运行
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
            "图书馆一共有多少本书？",
            "价格最贵的书是哪几本？",
            "科幻类的书有哪些？",
            "已经借完的书有哪些？",
            "刘慈欣的书有哪些？",
            "把所有书删掉",
        ]:
            ask(q)

