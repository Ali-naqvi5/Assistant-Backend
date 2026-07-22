

from __future__ import annotations

import asyncio
import contextvars
import copy
import json
import os
import re
import shutil
import socket
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from langchain.agents import create_agent
from langchain_core.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import MemorySaver


event_queue: contextvars.ContextVar["asyncio.Queue | None"] = contextvars.ContextVar(
    "khadim_event_queue", default=None
)

# action_id -> Future[bool]; resolved True/False by POST /confirm.
pending_actions: dict[str, asyncio.Future] = {}

# Gemini stops reliably picking tools past ~50 function declarations (it returns an
# empty STOP response with no error). Keep the exposed toolset under this.
_GEMINI_TOOL_CEILING = 45


async def emit(event: dict) -> None:
    """Push an event to the current run's queue, if one is active."""
    q = event_queue.get()
    if q is not None:
        await q.put(event)


# ---------------------------------------------------------------------------
# System prompt: persona + safety rules
# ---------------------------------------------------------------------------
# Kept deliberately SHORT: Gemini 2.5 Flash intermittently returns empty responses
# when a long, multi-rule system prompt stacks on top of many large tool schemas.
SYSTEM_PROMPT = (
    "You are Khadim, a concise personal assistant with tools for GitHub, Gmail, "
    "Google Calendar, web search, and web fetch. Use tools for real data; never "
    "invent results. For general questions (weather, news, facts, current events), "
    "use web search first; only use fetch when you already have a specific URL. "
    "Before sending an email, first search the inbox to resolve the recipient's real "
    "address — never guess it. Dangerous actions (send email, create/delete repos or "
    "events, push, delete files) are confirmed with the user automatically before they "
    "run; just call the tool. If one is cancelled, say so and do not retry."
)


_SAFE_PREFIXES = (
    "get_", "list_", "search_", "read_", "fetch", "query", "describe",
    "find_", "view_", "download_", "count_",
)
_DANGEROUS_SUBSTRINGS = (
    "create", "delete", "remove", "update", "send", "push", "merge", "fork",
    "cancel", "modify", "write", "reply", "trash", "archive", "move", "rename",
    "close", "reopen", "dispatch", "add_", "set_", "put_", "patch",
)


def needs_confirmation(tool: BaseTool) -> bool:
    md = tool.metadata or {}
    name = tool.name.lower()
    if md.get("destructiveHint") is True:
        return True
    if any(name.startswith(p) for p in _SAFE_PREFIXES):
        return False
    if md.get("readOnlyHint") is True:
        return False
    if any(s in name for s in _DANGEROUS_SUBSTRINGS):
        return True
    if md.get("readOnlyHint") is False:
        return True
    return False


def summarize_action(tool_name: str, args: dict) -> tuple[str, dict]:
    """Turn a tool call into (human_summary, structured details) for the UI."""
    a = args or {}
    name = tool_name.lower()
    to = a.get("to") or a.get("recipient") or a.get("recipient_email") or a.get("email")
    if "send" in name and ("mail" in name or "message" in name or to or a.get("subject")):
        subject = a.get("subject", "(no subject)")
        summary = f"Send email to {to or '(recipient not resolved!)'} — subject '{subject}'"
    elif ("repo" in name or "repository" in name) and "create" in name:
        summary = f"Create GitHub repository '{a.get('name') or a.get('repository') or '?'}'"
    elif ("repo" in name or "repository" in name) and "delete" in name:
        summary = f"DELETE GitHub repository '{a.get('repo') or a.get('repository') or a.get('name') or '?'}'"
    elif "event" in name and ("create" in name or "insert" in name):
        summary = f"Create calendar event '{a.get('summary') or a.get('title') or '?'}'"
    elif "event" in name and ("delete" in name or "cancel" in name):
        summary = f"Delete calendar event '{a.get('event_id') or a.get('summary') or '?'}'"
    elif "push" in name:
        summary = f"Push commits ({a.get('repo') or a.get('repository') or 'repo'})"
    else:
        preview = ", ".join(f"{k}={v!r}" for k, v in list(a.items())[:4])
        summary = f"{tool_name}({preview[:120]})"
    return summary, dict(a)


def _short(result) -> str:
    """A compact, human string summarizing a tool result for the UI."""
    text = result[0] if isinstance(result, tuple) else result
    s = str(text).replace("\n", " ").strip()
    return (s[:140] + "…") if len(s) > 140 else s


def _gemini_safe_schema(node):
    """Recursively drop JSON-schema constructs Gemini's function-calling rejects.
    Gemini only allows `enum` on strings, so an enum with any non-string member
    (e.g. GitHub's issue_write `delete: {enum:[true]}`) is removed, keeping the
    property and its type intact."""
    if isinstance(node, dict):
        node = {k: _gemini_safe_schema(v) for k, v in node.items()}
        enum = node.get("enum")
        if isinstance(enum, list) and any(not isinstance(v, str) for v in enum):
            node.pop("enum", None)
        return node
    if isinstance(node, list):
        return [_gemini_safe_schema(v) for v in node]
    return node


def _gemini_safe(tool: BaseTool) -> BaseTool:
    """Return the tool with a Gemini-compatible args_schema (dict schemas only)."""
    schema = tool.args_schema
    if isinstance(schema, dict):
        return tool.model_copy(
            update={"args_schema": _gemini_safe_schema(copy.deepcopy(schema))}
        )
    return tool


def _guard(tool: BaseTool, server: str) -> BaseTool:
    """Wrap a tool so state-changing calls emit events and pause for approval."""
    original = tool.coroutine
    dangerous = needs_confirmation(tool)

    async def guarded(**kwargs):
        if dangerous:
            action_id = str(uuid.uuid4())
            human_summary, details = summarize_action(tool.name, kwargs)
            await emit({
                "type": "confirmation_required",
                "action_id": action_id,
                "action": tool.name,
                "server": server,
                "human_summary": human_summary,
                "details": details,
            })
            # Pause this run until POST /confirm resolves the future.
            q = event_queue.get()
            if q is None:  # no channel to ask on -> fail closed
                return (f"Cancelled: {tool.name} needs confirmation but none is available.", None)
            fut = asyncio.get_running_loop().create_future()
            pending_actions[action_id] = fut
            try:
                approved = await fut
            finally:
                pending_actions.pop(action_id, None)
            if not approved:
                await emit({"type": "tool_result", "tool": tool.name,
                            "summary": "Cancelled by the user."})
                return (f"The user CANCELLED {tool.name}; it was not executed. "
                        "Tell the user it was cancelled and do not retry.", None)

        await emit({"type": "tool_call", "server": server, "tool": tool.name, "args": kwargs})
        result = await original(**kwargs)
        await emit({"type": "tool_result", "tool": tool.name, "summary": _short(result)})
        await emit({"type": "thinking"})
        return result

    return tool.model_copy(update={"coroutine": guarded})


# ---------------------------------------------------------------------------
# MCP server configuration (only servers whose creds are present are attempted)
# ---------------------------------------------------------------------------
_SERVERS_FILE = Path(__file__).resolve().parent / "mcp_servers.json"
_ENV_PLACEHOLDER = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _interpolate(value: str) -> str:
    """Fill ${VAR} and ${VAR:-default} in a string from the environment (.env).
    An unset var with no default becomes an empty string (the caller drops it)."""
    def repl(m: "re.Match[str]") -> str:
        var, default = m.group(1), m.group(2)
        val = os.getenv(var)
        if val:
            return val
        return default if default is not None else ""
    return _ENV_PLACEHOLDER.sub(repl, value)


def _resolve_command(command: str) -> str | None:
    """Absolute path to `command`: PATH first, then common per-user install dirs.
    uv installs uvx/uv to ~/.local/bin, which is often absent from the PATH of a
    process not started from an interactive shell (IDE terminals, services). This
    keeps the MCP servers working regardless of how the backend is launched."""
    exe = shutil.which(command)
    if exe:
        return exe
    exts = ("", ".exe", ".cmd", ".bat") if os.name == "nt" else ("",)
    for d in (Path.home() / ".local" / "bin", Path.home() / ".cargo" / "bin"):
        for ext in exts:
            p = d / f"{command}{ext}"
            if p.exists():
                return str(p)
    return None


def _server_configs() -> tuple[dict, list[str]]:
    
    if not _SERVERS_FILE.exists():
        raise RuntimeError(f"MCP server config not found: {_SERVERS_FILE}")
    try:
        raw = json.loads(_SERVERS_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise RuntimeError(f"{_SERVERS_FILE.name} is not valid JSON: {e}") from e

    configs: dict = {}
    skipped: list[str] = []
    for name, spec in (raw.get("mcpServers") or {}).items():
        if spec.get("disabled"):
            skipped.append(name)
            continue

        missing_env = [v for v in spec.get("requiresEnv", []) if not os.getenv(v)]
        if missing_env:
            print(f"[khadim] '{name}' skipped — missing env: {', '.join(missing_env)}")
            skipped.append(name)
            continue

        # Remote HTTP servers (streamable_http / sse) are addressed by URL, not a
        # local command — e.g. the persistent multi-user google_workspace server.
        transport = spec.get("transport", "stdio")
        if transport in ("streamable_http", "sse") or "url" in spec:
            configs[name] = {"transport": transport, "url": _interpolate(spec["url"])}
            continue

        exe = _resolve_command(spec["command"])
        if not exe:
            print(f"[khadim] '{name}' skipped — command not found: {spec['command']}")
            skipped.append(name)
            continue

        entry: dict = {
            "command": exe,
            "args": [_interpolate(a) for a in spec.get("args", [])],
            "transport": spec.get("transport", "stdio"),
        }
        env = {k: _interpolate(v) for k, v in (spec.get("env") or {}).items()}
        env = {k: v for k, v in env.items() if v != ""}  # drop unset optionals
        if env:
            entry["env"] = env
        configs[name] = entry

    return configs, skipped


# ---------------------------------------------------------------------------
# Persistent Google Workspace MCP server (multi-user OAuth)
# ---------------------------------------------------------------------------
# Gmail/Calendar auth is interactive: the user approves in a browser and Google
# redirects back to <server>/oauth2callback a minute later. That only works if a
# server is STILL LISTENING when the redirect arrives — so workspace-mcp must be a
# long-lived process, not a per-call subprocess. We run ONE such server (multi-user:
# each person authorizes their own account; tokens are cached per-email server-side)
# and connect to it over HTTP. In a real deployment you'd run it as a separate
# service/sidecar and point WORKSPACE_MCP_URL at it; locally we spawn and supervise
# it ourselves so `uvicorn` is still the only command you run.
WORKSPACE_MCP_PORT = int(os.getenv("WORKSPACE_MCP_PORT", "8000"))


def _google_configured() -> bool:
    return bool(os.getenv("GOOGLE_OAUTH_CLIENT_ID") and os.getenv("GOOGLE_OAUTH_CLIENT_SECRET"))


def _port_open(host: str, port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex((host, port)) == 0


def _terminate(proc: subprocess.Popen) -> None:
    """Kill a process tree (workspace-mcp spawns children under uvx)."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            proc.terminate()
    except Exception:
        pass


async def _start_workspace_server() -> subprocess.Popen | None:
    """Start a persistent, multi-user workspace-mcp on WORKSPACE_MCP_PORT.

    Returns the process, or None when we should NOT manage one here:
      * WORKSPACE_MCP_URL is set  -> an external/sidecar server owns it (production);
      * Google creds are absent   -> Gmail/Calendar disabled;
      * the port is already taken  -> assume an instance is already running;
      * uvx is missing             -> can't launch it.
    """
    if os.getenv("WORKSPACE_MCP_URL"):
        return None
    if not _google_configured():
        return None
    if _port_open("127.0.0.1", WORKSPACE_MCP_PORT):
        print(f"[khadim] workspace-mcp: port {WORKSPACE_MCP_PORT} already in use — "
              "assuming an instance is already running.")
        return None
    uvx = _resolve_command("uvx")
    if not uvx:
        print("[khadim] workspace-mcp: 'uvx' not found — Gmail/Calendar disabled.")
        return None

    env = os.environ.copy()
    env["WORKSPACE_MCP_PORT"] = str(WORKSPACE_MCP_PORT)
    # Multi-user: never pin the server to one account, even if a stale
    # USER_GOOGLE_EMAIL lingers in .env — each user authorizes their own.
    env.pop("USER_GOOGLE_EMAIL", None)
    # Allow the http://localhost callback in local dev. On a real host the server
    # is fronted by HTTPS, so callers should NOT set this there.
    env.setdefault("OAUTHLIB_INSECURE_TRANSPORT", "1")
    print(f"[khadim] starting workspace-mcp (multi-user) on :{WORKSPACE_MCP_PORT}…")
    proc = subprocess.Popen(
        [uvx, "workspace-mcp", "--tools", "gmail", "calendar",
         "--transport", "streamable-http"],
        env=env,
    )
    for _ in range(120):  # up to ~60s (first run may download the package)
        if proc.poll() is not None:
            print(f"[khadim] workspace-mcp exited early (code {proc.returncode}); "
                  "Gmail/Calendar disabled.")
            return None
        if _port_open("127.0.0.1", WORKSPACE_MCP_PORT):
            print(f"[khadim] workspace-mcp listening on :{WORKSPACE_MCP_PORT}.")
            return proc
        await asyncio.sleep(0.5)
    print("[khadim] workspace-mcp did not start listening in time; Gmail/Calendar disabled.")
    _terminate(proc)
    return None


@dataclass
class KhadimRuntime:
    agent: object
    connected_servers: list[str] = field(default_factory=list)
    failed_servers: list[str] = field(default_factory=list)
    _client: MultiServerMCPClient | None = None
    _workspace_proc: subprocess.Popen | None = None

    async def aclose(self) -> None:
        # HTTP/stdio tools open a fresh connection per call, so there are no
        # long-lived MCP sessions to close. We do stop the workspace-mcp server
        # we spawned, if any.
        self._client = None
        if self._workspace_proc is not None:
            _terminate(self._workspace_proc)
            self._workspace_proc = None


async def create_khadim() -> KhadimRuntime:
    """Connect to every configured MCP server, degrading gracefully, and build
    the Gemini ReAct agent over whatever tools we managed to discover."""
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("GOOGLE_API_KEY is not set. Add it to .env before starting Khadim.")

    # Bring up the persistent Google Workspace server BEFORE we try to list its
    # tools (no-op if creds are absent or an external one is configured).
    workspace_proc = await _start_workspace_server()

    configs, skipped = _server_configs()
    connected: list[str] = []
    failed: list[str] = list(skipped)
    tools: list[BaseTool] = []

    client = MultiServerMCPClient(configs) if configs else None
    for name in configs:
        try:
            server_tools = await client.get_tools(server_name=name)
            tools.extend(_guard(_gemini_safe(t), server=name) for t in server_tools)
            connected.append(name)
            print(f"[khadim] connected to MCP server '{name}' ({len(server_tools)} tools)")
        except Exception as e:  # one bad integration must not sink the others
            failed.append(name)
            print(f"[khadim] WARNING: MCP server '{name}' failed to connect: "
                  f"{type(e).__name__}: {e}")

    for name in skipped:
        print(f"[khadim] WARNING: MCP server '{name}' not configured — skipping.")

    # Gemini silently returns empty responses past ~50 function declarations.
    if len(tools) > _GEMINI_TOOL_CEILING:
        print(f"[khadim] WARNING: {len(tools)} tools exposed (>{_GEMINI_TOOL_CEILING}). "
              "Gemini may return empty replies; narrow GITHUB_TOOLSETS to reduce this.")

    # thinking_budget=0 disables Gemini 2.5's "thinking". With many large tool
    # schemas the thinking model intermittently reasons itself into an EMPTY
    # response (finish_reason STOP, no content, no tool call). Disabling it makes
    # tool selection direct, reliable, faster, and cheaper. Verified 6/6 vs flaky.
    # max_retries retries transient Gemini failures (5xx / timeouts) with backoff;
    # timeout stops a hung request from blocking the stream forever. Terminal
    # failures still surface to the UI as a friendly message (see app.py).
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.5,
        thinking_budget=0,
        max_retries=3,
        timeout=60,
    )
    agent = create_agent(
        llm, tools, system_prompt=SYSTEM_PROMPT, checkpointer=MemorySaver(),
    )
    print(f"[khadim] agent ready with {len(tools)} tools from {connected or 'no servers'}")
    return KhadimRuntime(agent=agent, connected_servers=connected,
                        failed_servers=failed, _client=client,
                        _workspace_proc=workspace_proc)
