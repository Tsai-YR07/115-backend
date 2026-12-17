
import json
import os
import sys

import requests

API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL = "minimaxai/minimax-m3.1-flash"
API_KEY = os.environ.get("NVIDIA_API_KEY")

MAX_STEPS = 6            # 比 Week 3 多一步，留給「失敗後重試」
HTTP_TIMEOUT = 10        # 秒
HTTP_BODY_LIMIT = 120    # http_get 的 body_summary 字數
FILE_LIMIT = 200         # read_file 回傳的字元數

# ---------- 工具 schema（給模型看的說明書） ----------
HTTP_GET_SCHEMA = {
    "type": "function",
    "function": {
        "name": "http_get",
        "description": "對指定網址發出 HTTP GET，回傳 status_code 與前 120 字內容摘要。"
                       "404 等狀態碼也會正常回傳，請自行判讀。",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "完整網址，例如 https://example.com"}
            },
            "required": ["url"],
        },
    },
}

READ_FILE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "讀取本機文字檔，回傳前 200 個字元。",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "檔案路徑，例如 notes.txt"}
            },
            "required": ["path"],
        },
    },
}


# ---------- 工具實作（只負責做事；出錯就讓例外丟出去，交給 dispatch 分類） ----------
def http_get(url):
    r = requests.get(url, timeout=HTTP_TIMEOUT)
    # 404 也算「工具成功執行」，狀態碼交給模型判斷
    return {"status_code": r.status_code, "body_summary": r.text[:HTTP_BODY_LIMIT]}


def read_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return {"path": path, "content": f.read(FILE_LIMIT)}


# ---------- 工具註冊表：schema 與 handler 放在同一張表 ----------
TOOLS = {
    "http_get": {"schema": HTTP_GET_SCHEMA, "handler": http_get},
    "read_file": {"schema": READ_FILE_SCHEMA, "handler": read_file},
}
# 送給模型的 tools 由同一張表產生，新增工具只要改一個地方
TOOL_SCHEMAS = [t["schema"] for t in TOOLS.values()]


# ---------- 信封格式：成功與失敗共用同一個形狀 ----------
def ok(tool, result):
    return {"ok": True, "tool": tool, "result": result}


def fail(tool, error_type, message, **extra):
    return {"ok": False, "tool": tool, "error": {"type": error_type, "message": message, **extra}}


def dispatch(name, arguments):
    if name not in TOOLS:
        return fail(name, "unknown_tool", f"沒有名為 {name} 的工具", available=list(TOOLS))

    try:
        args = json.loads(arguments) if isinstance(arguments, str) else arguments
    except json.JSONDecodeError as e:
        return fail(name, "bad_arguments_json", f"arguments 不是合法 JSON：{e}")
    if not isinstance(args, dict):
        return fail(name, "bad_arguments_json", "arguments 必須是 JSON 物件")

    required = TOOLS[name]["schema"]["function"]["parameters"].get("required", [])
    missing = [k for k in required if k not in args]
    if missing:
        return fail(name, "missing_argument", f"缺少必填參數：{', '.join(missing)}", missing=missing)

    try:
        return ok(name, TOOLS[name]["handler"](**args))
    except requests.Timeout:
        return fail(name, "timeout", f"超過 {HTTP_TIMEOUT} 秒沒有回應")
    except requests.ConnectionError as e:
        return fail(name, "connection_error", f"連線失敗：{e}")
    except FileNotFoundError:
        return fail(name, "file_not_found", f"找不到檔案：{args.get('path')}")
    except Exception as e:  # 最後一道防線：任何沒預料到的錯誤
        return fail(name, "tool_crashed", f"{type(e).__name__}: {e}")


def call_model(messages):
    if not API_KEY:
        sys.exit("找不到環境變數 NVIDIA_API_KEY")
    resp = requests.post(
        API_URL,
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
        json={"model": MODEL, "messages": messages, "tools": TOOL_SCHEMAS},
        timeout=60,
    )
    if not resp.ok:
        sys.exit(f"API error {resp.status_code}: {resp.text[:300]}")
    return resp.json()["choices"][0]["message"]


def run(task, model_fn=call_model):
    messages = [{"role": "user", "content": task}]

    for step in range(1, MAX_STEPS + 1):
        before = len(messages)
        msg = model_fn(messages)
        tool_calls = msg.get("tool_calls")

        if not tool_calls:  # 停止條件：沒有 tool_calls
            messages.append({"role": "assistant", "content": msg.get("content")})
            print(f"step {step} final messages {before} -> {len(messages)} stop: no tool_calls")
            return msg.get("content")

        messages.append(msg)  # assistant 原樣追加
        for tc in tool_calls:
            name = tc["function"]["name"]
            envelope = dispatch(name, tc["function"]["arguments"])
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": json.dumps(envelope, ensure_ascii=False),  # 失敗也照樣回填
            })
            err = "" if envelope["ok"] else f" error.type={envelope['error']['type']}"
            print(f"step {step} tool {name} ok {envelope['ok']}{err} "
                  f"messages {before} -> {len(messages)}")

    print(f"max_steps {MAX_STEPS} reached")
    return None


def selftest():
    def timeout_tool(**_):
        raise requests.exceptions.ConnectTimeout("fake")  # 同時是 Timeout 與 ConnectionError

    def crash_tool(**_):
        raise ZeroDivisionError("boom")

    TOOLS["_timeout"] = {"schema": {"function": {"parameters": {"required": []}}}, "handler": timeout_tool}
    TOOLS["_crash"] = {"schema": {"function": {"parameters": {"required": []}}}, "handler": crash_tool}

    cases = [
        ("unknown_tool",       dispatch("no_such_tool", "{}")),
        ("bad_arguments_json", dispatch("http_get", "{not json")),
        ("missing_argument",   dispatch("http_get", "{}")),
        ("file_not_found",     dispatch("read_file", '{"path": "no_such_file.txt"}')),
        ("timeout",            dispatch("_timeout", "{}")),
        ("tool_crashed",       dispatch("_crash", "{}")),
    ]
    passed = True
    for expected, env in cases:
        got = env["error"]["type"] if not env["ok"] else "ok"
        flag = "PASS" if got == expected else "FAIL"
        passed &= got == expected
        print(f"{flag} expected={expected:<20} got={got}")

    script = iter([
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "read_file", "arguments": '{"path": "missing.txt"}'}}]},
        {"role": "assistant", "content": "讀取失敗：file_not_found，檔案不存在。"},
    ])
    seen = []

    def fake_model(messages):
        seen.append(list(messages))
        return next(script)

    answer = run("讀取 missing.txt", model_fn=fake_model)
    backfilled = json.loads(seen[1][-1]["content"])
    good = backfilled["ok"] is False and backfilled["error"]["type"] == "file_not_found"
    print(f"{'PASS' if good else 'FAIL'} 失敗紀錄有回填到第二輪的 messages；最終回答：{answer}")
    passed &= good
    print("ALL PASS" if passed else "SOME FAILED")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "success"
    if mode == "selftest":
        selftest()
    elif mode == "fail":
        print(run("請讀取檔案 notes_does_not_exist.txt 的內容；"
                  "如果讀不到，請改用 http_get 抓 https://example.com，並說明發生了什麼事。"))
    else:
        print(run("請用 http_get 抓 https://example.com，用一句話說明它是什麼網站。"))

