"""
调用 API 示例:

curl -X POST http://127.0.0.1:8080/mcp \
    -H "Content-Type: application/json" \
    -d '{
      "messages": [
        {
          "role": "user",
          "content": "Can you explain list comprehensions in Python?"
        }
      ]
    }'


curl -X POST http://127.0.0.1:8080/mcp \
    -H "Content-Type: application/json" \
    -d '{
      "messages": [
        {
          "role": "user",
          "content": "What is the new Polars DataFrame library?"
        }
      ]
    }'

"""

import os
import uuid
from typing import List, Dict
import requests
from fastapi import FastAPI
from pydantic import BaseModel
from mcp.server.fastmcp import FastMCP
from dotenv import load_dotenv
from rag_app import FAQEngine, PYTHON_FAQ_TEXT  # 假设 FAQEngine 代码已经存在

load_dotenv()

# === Config ===
MILVUS_HOST = os.getenv("MILVUS_HOST", "10.5.108.210")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")
MILVUS_USER = os.getenv("MILVUS_USER", "root")
MILVUS_PASSWORD = os.getenv("MILVUS_PASSWORD", "myMilvus")
COLLECTION_NAME = "python_faq_collection_cn"
HOST = "0.0.0.0"
PORT = 8080

# === Xinference LLM Config ===
LLM_API_BASE = os.getenv("LLM_API_BASE")
LLM_MODEL = os.getenv("LLM_MODEL")
LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", 0.1))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", 1000))
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", 60))

# === Xinference LLM Client ===
class XinferenceLLM:
    def __init__(self):
        if not all([LLM_API_BASE, LLM_MODEL, LLM_API_KEY]):
            print("警告：缺少 Xinference LLM 配置。")
        self.api_base = LLM_API_BASE
        self.model = LLM_MODEL
        self.api_key = LLM_API_KEY

    def _post(self, endpoint: str, payload: dict) -> dict:
        url = f"{self.api_base}{endpoint}"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=LLM_TIMEOUT)
        resp.raise_for_status()
        return resp.json()

    def generate_answer(self, query: str, context: str) -> str:
        system_prompt = (
            "你是一个乐于助人的助手。使用提供的上下文准确回答用户的问题。请用中文回答。"
        )
        prompt = f"用户问题：\n{query}\n\n上下文：\n{context}\n\n回答："
        payload = {
            "model": self.model,
            "temperature": LLM_TEMPERATURE,
            "max_tokens": LLM_MAX_TOKENS,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
        }
        try:
            result = self._post("/chat/completions", payload)
            choices = result.get("choices")
            if choices and isinstance(choices, list):
                first = choices[0]
                if "message" in first and "content" in first["message"]:
                    return first["message"]["content"]
                if "text" in first:
                    return first["text"]
            return str(result)
        except Exception as e:
            return f"[调用 Xinference LLM 时出错]: {e}"

# === Initialize FAQEngine and LLM ===
faq_engine = FAQEngine(
    milvus_host=MILVUS_HOST,
    milvus_port=MILVUS_PORT,
    collection_name=COLLECTION_NAME,
    milvus_user=MILVUS_USER,
    milvus_password=MILVUS_PASSWORD
)
faq_engine.setup_collection(PYTHON_FAQ_TEXT)
llm = XinferenceLLM()

# === FastMCP Server ===
mcp_server = FastMCP("MCP-RAG-App")

# Get the MCP ASGI app
mcp_app = mcp_server.streamable_http_app()

# Create a FastAPI app and mount the MCP server
app = FastAPI()
app.mount("/mcp-server", mcp_app)

# === FireCrawl Web Search Tool ===
@mcp_server.tool()
def firecrawl_web_search_tool(query: str) -> List[str]:
    api_key = os.getenv("FIRECRAWL_API_KEY")
    if not api_key:
        return ["错误：未设置 FIRECRAWL_API_KEY。"]
    url = "https://api.firecrawl.dev/v1/search"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"query": query, "timeout": 60000}
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json().get("data", [])

        # Format the search results as strings in Chinese
        if not data:
            return ["未找到相关结果。"]

        formatted_results = []
        for item in data:
            if isinstance(item, dict):
                # Extract markdown content, title, and url
                markdown = item.get("markdown", "")
                title = item.get("title", "")
                url_found = item.get("url", "")

                # Format as a readable string in Chinese
                result = f"标题：{title}\n网址：{url_found}\n\n{markdown}"
                formatted_results.append(result)
            elif isinstance(item, str):
                formatted_results.append(item)

        return formatted_results if formatted_results else ["未找到相关结果。"]
    except Exception as e:
        return [f"调用 Firecrawl 时出错：{e}"]

# === Python FAQ Tool ===
@mcp_server.tool()
def python_faq_retrieval_tool(query: str) -> str:
    if not isinstance(query, str):
        raise TypeError("查询内容必须是字符串。")
    if faq_engine is None:
        return "FAQ 引擎未初始化。"
    retrieved_context = faq_engine.answer_question(query)
    llm_answer = llm.generate_answer(query, retrieved_context)
    return llm_answer

# === MCPRequest Pydantic Model ===
class MCPMessage(BaseModel):
    role: str
    content: str

class MCPRequest(BaseModel):
    messages: List[MCPMessage]

# === /mcp Endpoint with automatic tool routing ===
@app.post("/mcp")
def mcp_endpoint(req: MCPRequest):
    responses = []

    for msg in req.messages:
        if msg.role != "user":
            continue
        query = msg.content
        tool_call_id = f"call_{uuid.uuid4().hex[:8]}"

        # Step 1: FAQ
        retrieved_context = faq_engine.answer_question(query)
        if "我在知识库中找不到相关答案" not in retrieved_context:
            # FAQ has answer
            llm_answer = llm.generate_answer(query, retrieved_context)
            tool_call = {
                "id": tool_call_id,
                "type": "function",
                "function": {
                    "name": "python_faq_retrieval_tool",
                    "arguments": f'{{"query": "{query}"}}'
                }
            }
            responses.append({"role": "assistant", "tool_calls": [tool_call]})
            responses.append({
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": "python_faq_retrieval_tool",
                "content": llm_answer
            })
        else:
            # FAQ empty → call Web Search
            web_results = firecrawl_web_search_tool(query)
            tool_call = {
                "id": tool_call_id,
                "type": "function",
                "function": {
                    "name": "firecrawl_web_search_tool",
                    "arguments": f'{{"query": "{query}"}}'
                }
            }
            responses.append({"role": "assistant", "tool_calls": [tool_call]})
            responses.append({
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": "firecrawl_web_search_tool",
                "content": "\n\n".join(web_results)
            })

    return {"messages": responses}

# === Run Server ===
if __name__ == "__main__":
    print(f"正在启动 MCP 服务器，地址：http://{HOST}:{PORT}")
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)
