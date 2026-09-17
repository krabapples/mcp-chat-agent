"""Chat agent over any OpenAI-compatible API, with optional MCP tool calling.

Serves a small web UI and a JSON `/chat` endpoint. Requests go to whatever
OpenAI-compatible endpoint `GATEWAY_BASE_URL` points at. When `MCP_ENABLED` is
set, the agent spawns the Context7 MCP server as a stdio subprocess and lets the
model call its tools.
"""
import json
import logging
import os
import sys

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from openai import APIStatusError, AsyncOpenAI
from pydantic import BaseModel

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# Application logger -> stdout (captured by `docker compose logs agent`).
log = logging.getLogger("agent")
if not log.handlers:
    _h = logging.StreamHandler(sys.stdout)
    _h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    log.addHandler(_h)
    log.setLevel(logging.INFO)
    log.propagate = False

# Optional extra HTTP headers for the upstream endpoint, supplied as a JSON
# object string (e.g. provider routing headers required by your gateway).
_extra_headers = {}
_eh_raw = os.environ.get("EXTRA_HEADERS", "").strip()
if _eh_raw:
    try:
        _extra_headers = json.loads(_eh_raw)
    except json.JSONDecodeError:
        raise RuntimeError("EXTRA_HEADERS must be a JSON object string")

client = AsyncOpenAI(
    base_url=os.environ["GATEWAY_BASE_URL"],
    api_key=os.environ["GATEWAY_API_KEY"],
    default_headers=_extra_headers or None,
)
MODEL = os.environ.get("MODEL", "gpt-4o")
SYSTEM_PROMPT = os.environ.get(
    "SYSTEM_PROMPT", "You are a concise, helpful assistant."
)
MCP_ENABLED = os.environ.get("MCP_ENABLED", "true").lower() != "false"
UI_TITLE = os.environ.get("UI_TITLE", "Agent Chat")
UI_SUBTITLE = os.environ.get("UI_SUBTITLE", "")
CONTEXT7_CMD = os.environ.get("CONTEXT7_CMD", "context7-mcp")
CONTEXT7_API_KEY = os.environ.get("CONTEXT7_API_KEY", "").strip()
MAX_TOOL_STEPS = int(os.environ.get("MAX_TOOL_STEPS", "6"))


def _context7_params() -> StdioServerParameters:
    args = ["--api-key", CONTEXT7_API_KEY] if CONTEXT7_API_KEY else []
    return StdioServerParameters(command=CONTEXT7_CMD, args=args)


app = FastAPI(title="Chat Agent")


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


def _tool_input_schema(t):
    """The MCP SDK exposes a tool's JSON schema as `inputSchema` (<=1.x) or
    `input_schema` (newer releases); accept either."""
    schema = getattr(t, "inputSchema", None) or getattr(t, "input_schema", None)
    return schema or {"type": "object", "properties": {}}


def _mcp_tools_to_openai(mcp_tools):
    """Convert MCP tool definitions into OpenAI function-tool schema."""
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": _tool_input_schema(t),
            },
        }
        for t in mcp_tools
    ]


def _tool_result_text(result) -> str:
    parts = [getattr(c, "text", "") for c in result.content if getattr(c, "type", None) == "text"]
    return "\n".join(p for p in parts if p) or "(no textual content returned)"


async def _run_loop(messages, session=None, tools=None):
    """Drive chat completions, executing MCP tool calls until the model answers."""
    for _ in range(MAX_TOOL_STEPS):
        resp = await client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools or None,
        )
        msg = resp.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            return resp
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            result = await session.call_tool(tc.function.name, args)
            messages.append(
                {"role": "tool", "tool_call_id": tc.id, "content": _tool_result_text(result)}
            )
    # Ran out of tool steps -- force a final answer without tools.
    return await client.chat.completions.create(model=MODEL, messages=messages)


def _find_api_status_error(exc):
    """Walk (possibly nested) ExceptionGroups to find an OpenAI APIStatusError."""
    if isinstance(exc, APIStatusError):
        return exc
    for sub in getattr(exc, "exceptions", ()) or ():
        found = _find_api_status_error(sub)
        if found:
            return found
    return None


@app.get("/health")
async def health():
    return {"status": "ok", "model": MODEL, "mcp": MCP_ENABLED}


@app.get("/", response_class=HTMLResponse)
def index():
    subtitle = f"<small>{UI_SUBTITLE}</small>" if UI_SUBTITLE else ""
    return INDEX_HTML.replace("__UI_TITLE__", UI_TITLE).replace("__UI_SUBTITLE__", subtitle)


@app.post("/chat")
async def chat(req: ChatRequest):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": req.message},
    ]

    try:
        if MCP_ENABLED:
            async with stdio_client(_context7_params()) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = _mcp_tools_to_openai((await session.list_tools()).tools)
                    resp = await _run_loop(messages, session=session, tools=tools)
        else:
            resp = await _run_loop(messages)
    except Exception as e:
        # MCP's stdio_client uses an anyio task group, so an upstream HTTP error
        # can surface wrapped in an ExceptionGroup -- dig out the API error and
        # report it as a clean 502 rather than an opaque 500.
        api_err = _find_api_status_error(e)
        if api_err is None:
            raise
        log.warning("upstream request failed: %s", api_err.status_code)
        return JSONResponse(
            status_code=502,
            content={
                "error": "upstream request failed",
                "status": api_err.status_code,
                "model": MODEL,
            },
        )

    return {
        "reply": resp.choices[0].message.content,
        "model": resp.model,
        "usage": resp.usage.model_dump() if resp.usage else None,
    }


INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__UI_TITLE__</title>
<style>
  :root { color-scheme: light dark; }
  * { box-sizing: border-box; }
  body { font-family: system-ui, sans-serif; margin: 0; height: 100vh;
         display: flex; flex-direction: column; background: #f6f7f9; color: #111; }
  header { padding: 12px 16px; background: #1f2937; color: #fff; font-weight: 600;
           display: flex; align-items: center; justify-content: space-between; gap: 12px; }
  header small { font-weight: 400; opacity: .7; margin-left: 8px; }
  #reset { padding: 6px 12px; font-size: 13px; font-weight: 500; background: transparent;
           border: 1px solid rgba(255,255,255,.35); color: #fff; border-radius: 8px; }
  #reset:hover { background: rgba(255,255,255,.12); }
  #sid { font-weight: 400; font-size: 11px; opacity: .55; margin-left: 8px; }
  #log { flex: 1; overflow-y: auto; padding: 16px; display: flex;
         flex-direction: column; gap: 12px; }
  .msg { max-width: 75%; padding: 10px 14px; border-radius: 14px; white-space: pre-wrap;
         line-height: 1.4; }
  .user { align-self: flex-end; background: #2563eb; color: #fff; border-bottom-right-radius: 4px; }
  .bot  { align-self: flex-start; background: #fff; border: 1px solid #e5e7eb; border-bottom-left-radius: 4px; }
  .meta { font-size: 11px; opacity: .55; margin-top: 4px; }
  form { display: flex; gap: 8px; padding: 12px; border-top: 1px solid #e5e7eb; background: #fff; }
  #input { flex: 1; padding: 10px 12px; border: 1px solid #d1d5db; border-radius: 10px;
           font: inherit; resize: none; }
  button { padding: 0 18px; border: 0; border-radius: 10px; background: #2563eb; color: #fff;
           font: inherit; cursor: pointer; }
  button:disabled { opacity: .5; cursor: default; }
</style>
</head>
<body>
<header>
  <span>__UI_TITLE__ __UI_SUBTITLE__<span id="sid"></span></span>
  <button id="reset" type="button" title="Clear the conversation and start a new session">↺ Reset session</button>
</header>
<div id="log"></div>
<form id="form">
  <textarea id="input" rows="1" placeholder="Type a message and press Enter…" autofocus></textarea>
  <button id="send" type="submit">Send</button>
</form>
<script>
  const log = document.getElementById('log');
  const form = document.getElementById('form');
  const input = document.getElementById('input');
  const send = document.getElementById('send');
  const resetBtn = document.getElementById('reset');
  const sid = document.getElementById('sid');

  const newSessionId = () => 'web-' + Math.random().toString(36).slice(2, 10);
  let sessionId = newSessionId();
  const showSession = () => { sid.textContent = 'session: ' + sessionId; };
  showSession();

  function resetSession() {
    log.innerHTML = '';
    sessionId = newSessionId();
    showSession();
    add('New session started — previous conversation cleared.', 'bot');
    input.focus();
  }
  resetBtn.addEventListener('click', resetSession);

  function add(text, cls, meta) {
    const div = document.createElement('div');
    div.className = 'msg ' + cls;
    div.textContent = text;
    if (meta) { const m = document.createElement('div'); m.className = 'meta'; m.textContent = meta; div.appendChild(m); }
    log.appendChild(div);
    log.scrollTop = log.scrollHeight;
    return div;
  }

  async function sendMessage(text) {
    add(text, 'user');
    send.disabled = true;
    const pending = add('…', 'bot');
    try {
      const r = await fetch('/chat', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ message: text, session_id: sessionId }),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || JSON.stringify(data));
      pending.textContent = data.reply;
      const u = data.usage;
      if (u) {
        const m = document.createElement('div'); m.className = 'meta';
        m.textContent = `${data.model} · ${u.total_tokens} tok`;
        pending.appendChild(m);
      }
    } catch (e) {
      pending.textContent = '⚠️ ' + e.message;
    } finally {
      send.disabled = false;
      input.focus();
    }
  }

  form.addEventListener('submit', (e) => {
    e.preventDefault();
    const text = input.value.trim();
    if (!text) return;
    input.value = '';
    sendMessage(text);
  });
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); }
  });
</script>
</body>
</html>"""
