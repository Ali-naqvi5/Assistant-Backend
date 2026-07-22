"""Khadim backend — FastAPI service exposing the agent over HTTP + SSE.

Endpoints:
  GET  /health   -> which MCP servers connected
  POST /chat     -> Server-Sent Events stream of the agent's progress
  POST /confirm  -> approve/reject a paused dangerous action

The heavy lifting (agent, MCP wiring, confirmation gate) lives in khadim_agent.py.
This file is only the HTTP contract and the SSE plumbing.
"""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import AIMessage, AIMessageChunk
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

import khadim_agent
from khadim_agent import create_khadim, event_queue, pending_actions

load_dotenv()

# Comma-separated list of allowed browser origins (local dev + deployed frontend).
# Trailing slashes are stripped — the browser's Origin header never carries one.
FRONTEND_ORIGINS = [
    o.strip().rstrip("/")
    for o in os.getenv("FRONTEND_ORIGIN", "http://localhost:3000").split(",")
    if o.strip()
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build Khadim on startup (this also brings up the persistent Google Workspace
    server, if configured); tear everything down on shutdown."""
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("GOOGLE_API_KEY is not set — see .env.example.")
    app.state.khadim = await create_khadim()
    try:
        yield
    finally:
        await app.state.khadim.aclose()


app = FastAPI(title="Khadim Backend", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ConfirmRequest(BaseModel):
    action_id: str
    approved: bool


@app.get("/health")
async def health():
    khadim = app.state.khadim
    return {
        "status": "ok",
        "connected_servers": khadim.connected_servers,
        "failed_servers": khadim.failed_servers,
    }


@app.post("/confirm")
async def confirm(req: ConfirmRequest):
    """Resolve a paused dangerous action. The awaiting tool call then proceeds."""
    fut = pending_actions.get(req.action_id)
    if fut is None:
        raise HTTPException(status_code=404, detail="unknown or already-resolved action_id")
    if fut.done():
        raise HTTPException(status_code=409, detail="action already resolved")
    fut.set_result(req.approved)
    return {"status": "accepted", "action_id": req.action_id, "approved": req.approved}


def _friendly_error(e: Exception) -> str:
    """Map an exception (usually from the Gemini API) to a calm, user-facing line.
    The raw error is still logged server-side for debugging."""
    low = f"{type(e).__name__}: {e}".lower()
    if any(k in low for k in ("resourceexhausted", "429", "rate limit", "quota")):
        return "Khadim is being rate-limited by the Gemini API. Wait a moment and try again."
    if any(k in low for k in ("500", "internal", "503", "unavailable", "deadline", "timeout", "timed out")):
        return "The Gemini API is temporarily unavailable or slow. Please try again in a moment."
    if any(k in low for k in ("unauthenticated", "api key", "permission", "401", "403")):
        return "Khadim couldn't authenticate with the Gemini API — check GOOGLE_API_KEY in .env."
    if any(k in low for k in ("400", "invalidargument", "invalid_argument")):
        return "The Gemini API rejected the request (400) — often a bad API key or an oversized message."
    return f"Something went wrong contacting the model ({type(e).__name__}). Please try again."


async def _run_agent(agent, session_id: str, message: str, queue: asyncio.Queue) -> None:
    """Drive one agent turn, pushing typed events onto `queue`. Runs as a task so
    the SSE generator can keep flushing events even while a tool is paused waiting
    for /confirm."""
    token = event_queue.set(queue)
    try:
        await queue.put({"type": "thinking"})
        final: str | None = None
        async for mode, chunk in agent.astream(
            {"messages": [("user", message)]},
            stream_mode=["updates", "messages"],
            config={"configurable": {"thread_id": session_id}, "recursion_limit": 50},
        ):
            if mode == "messages":
                msg, _meta = chunk
                # Stream answer tokens; tool-call deltas carry empty text and are skipped.
                if isinstance(msg, AIMessageChunk) and msg.text:
                    await queue.put({"type": "token", "text": msg.text})
            elif mode == "updates":
                for node in chunk.values():
                    for msg in (node or {}).get("messages", []):
                        if isinstance(msg, AIMessage) and not msg.tool_calls and msg.text:
                            final = msg.text
        await queue.put({"type": "final", "text": final or ""})
    except Exception as e:  # never crash the stream — report and end cleanly
        print(f"[khadim] /chat error: {type(e).__name__}: {e}")
        await queue.put({"type": "error", "message": _friendly_error(e)})
    finally:
        event_queue.reset(token)
        await queue.put(None)  # sentinel: end of stream


@app.post("/chat")
async def chat(req: ChatRequest):
    """Stream the agent's progress for one user message as SSE."""
    agent = app.state.khadim.agent
    queue: asyncio.Queue = asyncio.Queue()

    async def event_generator():
        run = asyncio.create_task(_run_agent(agent, req.session_id, req.message, queue))
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                # sse-starlette: `event` names the SSE event, `data` is the payload.
                yield {"event": event["type"], "data": json.dumps(event)}
        finally:
            if not run.done():
                run.cancel()

    return EventSourceResponse(event_generator())


@app.get("/")
async def root():
    return {"service": "khadim-backend", "docs": "/docs", "health": "/health"}
