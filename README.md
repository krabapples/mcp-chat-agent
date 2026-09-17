# MCP Chat Agent

A small FastAPI chat agent that talks to any **OpenAI-compatible** API and can call
tools over **MCP** (Model Context Protocol). It ships a minimal web UI and a JSON
`/chat` endpoint, and runs as a single container.

## Features

- Works with any OpenAI-compatible endpoint — OpenAI, a local inference server, or a gateway in front of one
- Optional MCP tool calling: spawns the [Context7](https://github.com/upstash/context7) MCP server as a stdio subprocess and exposes its tools to the model
- Multi-step tool loop with a configurable step ceiling
- Minimal dependency-free web UI with session reset and token counts
- Upstream HTTP errors surface as a clean `502`, not an opaque `500`

## Quick start

```bash
cp .env.example .env
# edit .env: set GATEWAY_BASE_URL and GATEWAY_API_KEY
docker compose up -d --build
```

The UI is then at `http://localhost:8100` (change with `PORT`).

### Running without Docker

```bash
pip install -r requirements.txt
export GATEWAY_BASE_URL="https://api.openai.com/v1"
export GATEWAY_API_KEY="sk-your-key-here"
export MCP_ENABLED=false
uvicorn app:app --host 0.0.0.0 --port 8000
```

MCP tool calling needs the Context7 server on `PATH`
(`npm install -g @upstash/context7-mcp`); the Docker image installs it for you.

## Configuration

| Variable | Required | Description | Default |
|---|---|---|---|
| `GATEWAY_BASE_URL` | Yes | OpenAI-compatible endpoint URL | — |
| `GATEWAY_API_KEY` | Yes | API key for that endpoint | — |
| `MODEL` | No | Model name to request | `gpt-4o` |
| `SYSTEM_PROMPT` | No | System message | `You are a concise, helpful assistant.` |
| `MCP_ENABLED` | No | Enable MCP tool calling | `true` |
| `CONTEXT7_CMD` | No | Context7 MCP executable | `context7-mcp` |
| `CONTEXT7_API_KEY` | No | API key passed to Context7 | — |
| `MAX_TOOL_STEPS` | No | Max tool round-trips before forcing an answer | `6` |
| `EXTRA_HEADERS` | No | Extra upstream headers, as a JSON object string | — |
| `UI_TITLE` | No | Title shown in the web UI | `Agent Chat` |
| `UI_SUBTITLE` | No | Subtitle shown in the web UI | — |
| `PORT` | No | Host port published by Compose | `8100` |

## API

### `GET /health`

```json
{ "status": "ok", "model": "gpt-4o-mini", "mcp": false }
```

### `POST /chat`

```bash
curl -X POST http://localhost:8100/chat \
  -H 'content-type: application/json' \
  -d '{"message": "Hello!", "session_id": "demo"}'
```

```json
{
  "reply": "Hi! How can I help?",
  "model": "gpt-4o-mini",
  "usage": { "prompt_tokens": 20, "completion_tokens": 9, "total_tokens": 29 }
}
```

`session_id` is optional and is used by the UI to group a conversation.

If the upstream endpoint returns an HTTP error, the response is a `502`:

```json
{ "error": "upstream request failed", "status": 401, "model": "gpt-4o-mini" }
```

## How tool calling works

When `MCP_ENABLED` is true, each `/chat` request:

1. Starts the Context7 MCP server as a stdio subprocess
2. Lists its tools and converts them to OpenAI function-tool schema
3. Runs the completion; if the model returns tool calls, executes them over MCP and feeds the results back
4. Repeats up to `MAX_TOOL_STEPS`, then forces a final answer with tools disabled

## Security notes

- Secrets come from the environment only — never commit your `.env` (it is gitignored)
- The agent has no authentication in front of it; put it behind a reverse proxy or auth layer before exposing it beyond localhost
- `EXTRA_HEADERS` is passed to the upstream verbatim, so treat it as sensitive

## License

MIT — see [LICENSE](LICENSE).
