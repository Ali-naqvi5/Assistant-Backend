# Khadim — Backend

FastAPI service exposing a Gemini-driven agent (`gemini-2.5-flash` + LangGraph
ReAct) over HTTP/SSE. Tools come from MCP servers: GitHub, Google Workspace
(Gmail + Calendar, multi-user OAuth), and web Fetch. No UI here — see `../frontend`.

```
Next.js frontend --HTTP--> app.py (FastAPI)
                              /health  /chat (SSE)  /confirm
                              |
                        khadim_agent.py
                    Gemini (brain) + MCP client
                    github / google_workspace / fetch  (hands)
```

A server with missing credentials is skipped, not fatal — `/health` reports
which ones are actually connected.

## Prerequisites

- **Python 3.11+**
- **uv** (`uvx`) — runs the Fetch and Google Workspace servers
- **Docker** — runs the GitHub server (only if you use GitHub)
- **Gemini API key** — the only hard requirement

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

Copy-Item .env.example .env
notepad .env          # set at least GOOGLE_API_KEY

.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8080 --reload
```

```powershell
curl.exe http://127.0.0.1:8080/health
```

With only `GOOGLE_API_KEY` set, `fetch` connects immediately and you can chat.
Configure GitHub and Google when you want those tools.

## Per-server setup

MCP servers are separate processes Khadim launches — you never `pip install`
them, just provide credentials in `.env`.

**Fetch** — nothing to configure; `uvx mcp-server-fetch` is launched automatically.

**GitHub** — fine-grained PAT from
https://github.com/settings/personal-access-tokens (grant Contents,
Administration, Issues/PRs as needed). Docker must be running.
```
GITHUB_PERSONAL_ACCESS_TOKEN=github_pat_xxx
```
No Docker? Set `GITHUB_MCP_COMMAND` to a native `github-mcp-server` binary instead.

**Google Workspace (Gmail + Calendar)** — multi-user OAuth via `workspace-mcp`,
run as one persistent server so the OAuth redirect always lands (Khadim starts
and supervises it locally; in production point `WORKSPACE_MCP_URL` at a sidecar).

1. Google Cloud Console → new/existing project → enable **Gmail API** and
   **Calendar API**.
2. **OAuth consent screen** → External → add **every account that will sign in**
   as a Test user (yourself, testers, mentor, etc.) while in "Testing" mode.
3. **Credentials → Create OAuth client ID** → Web application → Authorized
   redirect URIs:
   ```
   http://localhost:8000/oauth2callback          # local
   https://<your-workspace-mcp-host>/oauth2callback   # production
   ```
4. Put the client in `.env`:
   ```
   GOOGLE_OAUTH_CLIENT_ID=xxxxx.apps.googleusercontent.com
   GOOGLE_OAUTH_CLIENT_SECRET=xxxxx
   # WORKSPACE_MCP_URL=https://<host>/mcp   # production only
   ```

Each user's first Gmail/Calendar request gives them a Google sign-in link; their
token is cached per-email at `~/.google_workspace_mcp/credentials/`. The
Workspace server owns port **8000** for its callback, so run Khadim itself on
**8080**.

## Running

```powershell
# dev
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8080 --reload

# production-style (no --reload, bind all interfaces)
.\.venv\Scripts\python.exe -m uvicorn app:app --host 0.0.0.0 --port 8080
```

Set `FRONTEND_ORIGIN` in `.env` to your frontend's exact origin (CORS). Docs at
`/docs`. A terminal test client is included:
```powershell
.\.venv\Scripts\python.exe client.py "What's on my calendar tomorrow?"
```

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | `{status, connected_servers[], failed_servers[]}` |
| `POST /chat` | `{session_id, message}` → SSE stream of agent progress |
| `POST /confirm` | `{action_id, approved}` → resolves a paused dangerous action |

**SSE event types:** `thinking`, `tool_call` (`server`,`tool`,`args`),
`tool_result` (`tool`,`summary`), `token` (`text`), `final` (`text`),
`confirmation_required` (`action_id`,`action`,`server`,`human_summary`,`details`),
`error` (`message`).

**Confirmation handshake:** state-changing tools (send email, create/delete
repo, push, delete calendar event) pause and emit `confirmation_required`
instead of running. The frontend prompts the user and calls `/confirm`; the
paused run then resumes or is cancelled. Read-only tools run without asking.
Email is resolved via inbox search first, so you always approve a real address.

## Adding an MCP server

Edit **`mcp_servers.json`** — no code changes needed. Each entry:

```json
"brave": {
  "command": "uvx",
  "args": ["mcp-server-brave-search"],
  "requiresEnv": ["BRAVE_API_KEY"],
  "env": { "BRAVE_API_KEY": "${BRAVE_API_KEY}" }
}
```

`requiresEnv` skips the server gracefully if unset; `env` values interpolate
`${VAR}` / `${VAR:-default}` from `.env`. Add the secret to `.env`
(+ `.env.example`), restart — the frontend picks up new servers automatically.
Keep total tool count under ~45 (see below).

## Tuning notes

- **Thinking is disabled** (`thinking_budget=0`) — with many tool schemas,
  `gemini-2.5-flash`'s thinking mode intermittently returns an empty reply.
  Disabling it made tool selection reliable, faster, and cheaper.
- **GitHub defaults to the `repos` toolset** (`GITHUB_TOOLSETS`) — Gemini stops
  reliably picking tools past ~45–50 function declarations, silently. If Khadim
  ever replies with nothing, check tool count and thinking mode first.

## Troubleshooting

| Symptom | Fix |
|---|---|
| "GOOGLE_API_KEY is not set" | Add it to `.env`. |
| Empty replies | Too many tools or thinking re-enabled — see Tuning notes. |
| `github` in `failed_servers` | Missing PAT, or Docker not running. |
| `google_workspace` in `failed_servers` | Missing OAuth client id/secret, or `uvx` not on PATH. |
| OAuth redirect errors | Redirect URI in Google Cloud must exactly match the Workspace server's `/oauth2callback`. |
| Port conflict | Workspace server owns 8000; run Khadim on 8080. |
| CORS error in browser | Set `FRONTEND_ORIGIN` to your frontend's exact origin. |
