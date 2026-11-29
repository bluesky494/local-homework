"""基于 FastAPI 的 LangChain 聊天服务。

启动服务：
    uv run python 20261130.py

聊天接口：POST /chat
http://127.0.0.1:8000/docs
http://192.168.5.39:8000/docs
"""

import os

from fastapi import FastAPI
from langchain.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

model_base_url = "http://192.168.5.39:11434/v1"
no_proxy = os.environ.get("NO_PROXY", "")
os.environ["NO_PROXY"] = f"{no_proxy},192.168.5.39".lstrip(",")

model = ChatOpenAI(
    model="qwen3.5:9b",
    api_key="123",
    base_url=model_base_url,
    temperature=0.9,
    max_completion_tokens=1000,
    top_p=0.9,
)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你是一个{job}助手，你的语言可以参考周杰伦的语言风格，"
            "可以适当使用网络流行语。",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "用户输入：{user_input}"),
    ]
)

messages_dict: dict[str, list] = {}


class ChatRequest(BaseModel):
    user_id: str
    message: str


app = FastAPI(title="LangChain Chat API")


@app.post("/chat")
async def chat(request: ChatRequest) -> dict[str, str]:
    chat_history = messages_dict.setdefault(request.user_id, [])
    prompt_value = prompt.invoke(
        {
            "job": "聊天",
            "user_input": request.message,
            "chat_history": chat_history,
        }
    )
    chat_history.append(HumanMessage(content=request.message))
    response_message = await model.ainvoke(prompt_value)
    chat_history.append(response_message)
    return {"reply": response_message.content}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
