"""登录用户的对话历史存储。

- 游客仍然只用浏览器 localStorage；
- 登录用户由前端同步到这里，换设备登录也能看到历史；
- 会话与消息都按 user_id 隔离，接口只返回当前用户的数据。
"""

from __future__ import annotations

import json
import re
import time

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

try:  # 兼容两种启动方式
    from .auth import _connect, _db_lock, _user_from_request
except ImportError:
    from auth import _connect, _db_lock, _user_from_request

CONVO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_MESSAGES = 300
MAX_CONTENT = 20000
MAX_CONVERSATIONS = 300

router = APIRouter(prefix="/api/conversations", tags=["conversations"])


def init_db() -> None:
    with _db_lock, _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id         TEXT NOT NULL,
                user_id    INTEGER NOT NULL,
                title      TEXT NOT NULL DEFAULT '',
                mode       TEXT NOT NULL DEFAULT 'match',
                sub        TEXT NOT NULL DEFAULT 'standard',
                pinned     INTEGER NOT NULL DEFAULT 0,
                pinned_at  INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                PRIMARY KEY (user_id, id)
            );

            CREATE TABLE IF NOT EXISTS messages (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id         INTEGER NOT NULL,
                conversation_id TEXT NOT NULL,
                role            TEXT NOT NULL,
                content         TEXT NOT NULL,
                suggestions     TEXT,
                ts              INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_messages_convo
                ON messages(user_id, conversation_id);
            """
        )


init_db()


class MessageIn(BaseModel):
    role: str = Field(default="bot", max_length=16)
    content: str = Field(default="", max_length=MAX_CONTENT)
    suggestions: list[str] | None = None
    ts: int | None = None


class ConversationIn(BaseModel):
    title: str = Field(default="", max_length=200)
    mode: str = Field(default="match", max_length=20)
    sub: str = Field(default="standard", max_length=20)
    pinned: bool = False
    pinnedAt: int = 0
    createdAt: int | None = None
    updatedAt: int | None = None
    messages: list[MessageIn] = Field(default_factory=list)


def _require_user(request: Request) -> dict:
    user = _user_from_request(request)
    if not user:
        raise HTTPException(status_code=401, detail="未登录")
    return user


def _message_dict(row) -> dict:
    suggestions = []
    if row["suggestions"]:
        try:
            suggestions = json.loads(row["suggestions"])
        except (ValueError, TypeError):
            suggestions = []
    return {
        "role": row["role"],
        "content": row["content"],
        "suggestions": suggestions,
        "ts": row["ts"],
    }


def _conversation_dict(row, messages: list[dict]) -> dict:
    return {
        "id": row["id"],
        "title": row["title"],
        "mode": row["mode"],
        "sub": row["sub"],
        "pinned": bool(row["pinned"]),
        "pinnedAt": row["pinned_at"],
        "createdAt": row["created_at"],
        "updatedAt": row["updated_at"],
        "messages": messages,
    }


@router.get("")
def list_conversations(request: Request):
    user = _require_user(request)
    with _db_lock, _connect() as conn:
        rows = conn.execute(
            "SELECT id, title, mode, sub, pinned, pinned_at, created_at, updated_at"
            " FROM conversations WHERE user_id = ?"
            " ORDER BY pinned DESC, updated_at DESC LIMIT ?",
            (user["id"], MAX_CONVERSATIONS),
        ).fetchall()

        ids = [row["id"] for row in rows]
        grouped: dict[str, list[dict]] = {}
        if ids:
            placeholders = ",".join("?" for _ in ids)
            msg_rows = conn.execute(
                f"SELECT conversation_id, role, content, suggestions, ts"
                f" FROM messages WHERE user_id = ? AND conversation_id IN ({placeholders})"
                f" ORDER BY id",
                (user["id"], *ids),
            ).fetchall()
            for msg in msg_rows:
                grouped.setdefault(msg["conversation_id"], []).append(_message_dict(msg))

    return {"conversations": [_conversation_dict(row, grouped.get(row["id"], [])) for row in rows]}


@router.put("/{conversation_id}")
def upsert_conversation(conversation_id: str, payload: ConversationIn, request: Request):
    user = _require_user(request)

    if not CONVO_ID_RE.fullmatch(conversation_id):
        raise HTTPException(status_code=400, detail="会话 ID 不合法")
    if len(payload.messages) > MAX_MESSAGES:
        raise HTTPException(status_code=400, detail="单条会话消息过多")

    now_ms = int(time.time() * 1000)
    created_at = payload.createdAt or now_ms
    updated_at = payload.updatedAt or now_ms
    title = payload.title.strip()[:200] or "新对话"

    with _db_lock, _connect() as conn:
        existing = conn.execute(
            "SELECT 1 FROM conversations WHERE user_id = ? AND id = ?",
            (user["id"], conversation_id),
        ).fetchone()

        if existing:
            conn.execute(
                "UPDATE conversations SET title = ?, mode = ?, sub = ?, pinned = ?,"
                " pinned_at = ?, updated_at = ? WHERE user_id = ? AND id = ?",
                (title, payload.mode, payload.sub, int(payload.pinned),
                 payload.pinnedAt, updated_at, user["id"], conversation_id),
            )
        else:
            count = conn.execute(
                "SELECT COUNT(*) AS n FROM conversations WHERE user_id = ?", (user["id"],)
            ).fetchone()["n"]
            if count >= MAX_CONVERSATIONS:
                raise HTTPException(status_code=400, detail="历史会话数量已达上限")

            conn.execute(
                "INSERT INTO conversations"
                " (id, user_id, title, mode, sub, pinned, pinned_at, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (conversation_id, user["id"], title, payload.mode, payload.sub,
                 int(payload.pinned), payload.pinnedAt, created_at, updated_at),
            )

        conn.execute(
            "DELETE FROM messages WHERE user_id = ? AND conversation_id = ?",
            (user["id"], conversation_id),
        )
        for msg in payload.messages:
            role = msg.role if msg.role in {"user", "bot", "system"} else "bot"
            suggestions = json.dumps(msg.suggestions or [], ensure_ascii=False)
            conn.execute(
                "INSERT INTO messages"
                " (user_id, conversation_id, role, content, suggestions, ts)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (user["id"], conversation_id, role, msg.content,
                 suggestions, msg.ts or now_ms),
            )

    return {"ok": True}


@router.delete("/{conversation_id}")
def delete_conversation(conversation_id: str, request: Request):
    user = _require_user(request)

    with _db_lock, _connect() as conn:
        cur = conn.execute(
            "DELETE FROM conversations WHERE user_id = ? AND id = ?",
            (user["id"], conversation_id),
        )
        conn.execute(
            "DELETE FROM messages WHERE user_id = ? AND conversation_id = ?",
            (user["id"], conversation_id),
        )
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="会话不存在")

    return {"ok": True}
