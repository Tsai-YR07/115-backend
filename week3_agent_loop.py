import json
import os
import sys

import requests

BASE_URL = "https://integrate.api.nvidia.com/v1"
MODEL = "minimaxai/minimax-m3.1-flash"
API_KEY = os.environ.get("NVIDIA_API_KEY")

MAX_STEPS = 5          # 迴圈上限：硬性停止由程式決定
BODY_LIMIT = 500       # 工具輸出預算：body_summary 最多保留幾個字元
TIMEOUT = 30

HTTP_GET_TOOL = {
    "type": "function",
    "function": {
        "name": "http_get",
        "description": "對指定的 URL 發出 HTTP GET 請求，回傳 status_code 與內容摘要。",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "要請求的完整網址，例如 https://example.com",
                }
            },
            "required": ["url"],
        },
    },
}
TOOLS = [HTTP_GET_TOOL]


def call_model(messages):
    """送出整份 messages，每一輪都帶 tools；回傳 choices[0].message。"""
    if not API_KEY:
        sys.exit("找不到環境變數 NVIDIA_API_KEY")

    resp = requests.post(
        f"{BASE_URL}/chat/completions",
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        json={"model": MODEL, "messages": messages, "tools": TOOLS},
        timeout=TIMEOUT,
    )
    if not resp.ok:  # 非 2xx：印出錯誤並結束程式
        sys.exit(f"API error {resp.status_code}: {resp.text[:300]}")

    data = resp.json()
    usage = data.get("usage") or {}
    print(f"    usage.prompt_tokens={usage.get('prompt_tokens')}")
    return data["choices"][0]["message"]


def http_get(url):
    try:
        r = requests.get(url, timeout=TIMEOUT)
        return {"status_code": r.status_code, "body_summary": r.text[:BODY_LIMIT]}
    except requests.RequestException as e:
        return {"status_code": None, "body_summary": f"request failed: {e}"}


def dispatch(name, arguments):
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else arguments
    except json.JSONDecodeError:
        return {"error": "arguments is not valid JSON"}

    if name == "http_get":
        return http_get(args.get("url", ""))
    return {"error": f"unknown tool: {name}"}


# ---------- Week 3：執行迴圈 ----------
def run(task):
    messages = [{"role": "user", "content": task}]

    for step in range(1, MAX_STEPS + 1):
        before = len(messages)
        msg = call_model(messages)
        tool_calls = msg.get("tool_calls")

        # 停止條件：沒有 tool_calls（不是看 content 有沒有值）
        if not tool_calls:
            messages.append({"role": "assistant", "content": msg.get("content")})
            print(
                f"step {step} final messages {before} -> {len(messages)} "
                f"stop: no tool_calls"
            )
            return msg.get("content")

        messages.append(msg)

        for tc in tool_calls:
            name = tc["function"]["name"]
            result = dispatch(name, tc["function"]["arguments"])
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )
            print(
                f"step {step} tool_call {name} "
                f"messages {before} -> {len(messages)}"
            )

    print(f"max_steps {MAX_STEPS} reached")
    return None


if __name__ == "__main__":
    answer = run(
        "請依序抓取 https://example.com 與 https://example.org，"
        "各用一句話說明它是什麼網站。"
    )
    print("\n最終回答：", answer)