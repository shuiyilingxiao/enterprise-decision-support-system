"""用户认证：注册 / 登录 / 登出 / 当前会话。

设计要点：
- 密码使用 PBKDF2-HMAC-SHA256 加盐哈希后入库，绝不保存明文；
- 登录态使用随机 token + HttpOnly Cookie，服务端只保存 token 的 SHA-256；
- 用户与会话存放在 data/auth.db（SQLite），可用环境变量 DSS_DB 指定其他路径；
- 不依赖第三方加密库，全部使用 Python 标准库实现。
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

try:  # 兼容两种启动方式
    from .mailer import send_code as send_code_mail, smtp_configured
except ImportError:
    from mailer import send_code as send_code_mail, smtp_configured

COOKIE_NAME = "dss_session"
SESSION_HOURS = 12          # 未勾选“记住我”时的有效期
SESSION_DAYS_REMEMBER = 30  # 勾选“记住我”时的有效期
PBKDF2_ITERATIONS = 390_000

DB_PATH = Path(
    os.environ.get(
        "DSS_DB",
        Path(__file__).resolve().parent.parent / "data" / "auth.db",
    )
)

USERNAME_RE = re.compile(r"^[\w.\-]{2,20}$")  # \w 在 Python 中已包含中文
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]{2,}$")

# 登录失败限流（进程内，够单机演示使用）
FAIL_WINDOW_SECONDS = 600
FAIL_LIMIT = 10
_fails: dict[str, list[float]] = {}
_fails_lock = threading.Lock()

# 用于不存在账号时的等时校验，避免通过响应时间枚举用户
_DUMMY_HASH = "pbkdf2_sha256$390000$AAAAAAAAAAAAAAAAAAAAAA==$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="

router = APIRouter(prefix="/api/auth", tags=["auth"])


# --------------------------------------------------------------------------
# 数据库
# --------------------------------------------------------------------------
_db_lock = threading.Lock()


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> None:
    """建表；重复调用安全。"""
    with _db_lock, _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                username      TEXT NOT NULL UNIQUE COLLATE NOCASE,
                email         TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                created_at    INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                remember   INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS email_codes (
                email      TEXT NOT NULL,
                purpose    TEXT NOT NULL,
                code_hash  TEXT NOT NULL,
                attempts   INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL,
                PRIMARY KEY (email, purpose)
            );

            CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
            """
        )


init_db()


# --------------------------------------------------------------------------
# 密码哈希
# --------------------------------------------------------------------------
def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.b64decode(text.encode("ascii"))


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS
    )
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, iterations, salt_b64, digest_b64 = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        calc = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            _unb64(salt_b64),
            int(iterations),
        )
        return hmac.compare_digest(calc, _unb64(digest_b64))
    except (ValueError, TypeError, binascii.Error):
        return False


# --------------------------------------------------------------------------
# 会话
# --------------------------------------------------------------------------
def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _cookie_secure() -> bool:
    return os.environ.get("DSS_COOKIE_SECURE", "").lower() in {"1", "true", "yes"}


def _create_session(response: Response, user_id: int, remember: bool) -> None:
    token = secrets.token_urlsafe(32)
    now = int(time.time())
    ttl = SESSION_DAYS_REMEMBER * 86_400 if remember else SESSION_HOURS * 3_600

    with _db_lock, _connect() as conn:
        conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
        conn.execute(
            "INSERT INTO sessions (token_hash, user_id, remember, created_at, expires_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (_token_hash(token), user_id, int(remember), now, now + ttl),
        )

    response.set_cookie(
        COOKIE_NAME,
        token,
        max_age=ttl if remember else None,
        httponly=True,
        samesite="lax",
        secure=_cookie_secure(),
        path="/",
    )


def _user_from_request(request: Request) -> dict | None:
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        return None

    now = int(time.time())
    with _db_lock, _connect() as conn:
        row = conn.execute(
            """
            SELECT u.id, u.username, u.email, u.created_at
              FROM sessions s
              JOIN users u ON u.id = s.user_id
             WHERE s.token_hash = ? AND s.expires_at > ?
            """,
            (_token_hash(token), now),
        ).fetchone()
    return _public_user(row) if row else None


def _public_user(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "username": row["username"],
        "email": row["email"],
        "created_at": datetime.fromtimestamp(
            row["created_at"], tz=timezone.utc
        ).isoformat(),
    }


def _fail_count(key: str) -> int:
    now = time.time()
    with _fails_lock:
        recent = [t for t in _fails.get(key, []) if now - t < FAIL_WINDOW_SECONDS]
        _fails[key] = recent
        return len(recent)


def _record_fail(key: str) -> None:
    with _fails_lock:
        _fails.setdefault(key, []).append(time.time())


def _clear_fails(key: str) -> None:
    with _fails_lock:
        _fails.pop(key, None)


# --------------------------------------------------------------------------
# 邮箱验证码
# --------------------------------------------------------------------------
CODE_TTL_SECONDS = 600      # 10 分钟内有效
CODE_RESEND_SECONDS = 60    # 同一邮箱 60 秒内不能重复发送
CODE_MAX_ATTEMPTS = 5


def _hash_code(email: str, purpose: str, code: str) -> str:
    return hashlib.sha256(f"{email}:{purpose}:{code}".encode("utf-8")).hexdigest()


def _verify_code(email: str, purpose: str, code: str) -> None:
    """校验验证码；成功则消费掉，失败抛出 400。"""
    email = email.strip().lower()
    code = code.strip()
    now = int(time.time())
    error: str | None = None
    passed = False

    with _db_lock, _connect() as conn:
        row = conn.execute(
            "SELECT code_hash, attempts, expires_at FROM email_codes"
            " WHERE email = ? AND purpose = ?",
            (email, purpose),
        ).fetchone()

        if not row or row["expires_at"] <= now:
            conn.execute(
                "DELETE FROM email_codes WHERE email = ? AND purpose = ?",
                (email, purpose),
            )
            error = "验证码已失效，请重新获取"
        elif row["attempts"] >= CODE_MAX_ATTEMPTS:
            error = "验证码错误次数过多，请重新获取"
        elif not hmac.compare_digest(row["code_hash"], _hash_code(email, purpose, code)):
            conn.execute(
                "UPDATE email_codes SET attempts = attempts + 1"
                " WHERE email = ? AND purpose = ?",
                (email, purpose),
            )
            error = "验证码不正确"
        else:
            conn.execute(
                "DELETE FROM email_codes WHERE email = ? AND purpose = ?",
                (email, purpose),
            )
            passed = True

    if not passed:
        raise HTTPException(status_code=400, detail=error or "验证码校验失败")


# --------------------------------------------------------------------------
# 入参模型
# --------------------------------------------------------------------------
class RegisterIn(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=128)
    code: str = Field(default="", max_length=16)


class LoginIn(BaseModel):
    account: str = Field(min_length=1, max_length=254)
    password: str = Field(min_length=1, max_length=128)
    remember: bool = False


class SendCodeIn(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    purpose: Literal["register", "reset"]


class ResetIn(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    code: str = Field(min_length=1, max_length=16)
    password: str = Field(min_length=1, max_length=128)


# --------------------------------------------------------------------------
# 路由
# --------------------------------------------------------------------------
@router.post("/register", status_code=201)
def register(payload: RegisterIn, request: Request, response: Response):
    username = payload.username.strip()
    email = payload.email.strip().lower()
    password = payload.password

    if not USERNAME_RE.fullmatch(username):
        raise HTTPException(
            status_code=400, detail="用户名需为 2-20 个字符，可包含中文、字母、数字、下划线"
        )
    if not EMAIL_RE.fullmatch(email):
        raise HTTPException(status_code=400, detail="请输入有效的邮箱地址")
    if len(password) < 8 or not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
        raise HTTPException(status_code=400, detail="密码至少 8 位，且需同时包含字母与数字")
    if not payload.code.strip():
        raise HTTPException(status_code=400, detail="请输入邮箱验证码")

    password_hash = hash_password(password)
    now = int(time.time())

    # 先做重名检查，避免白白消耗验证码
    with _db_lock, _connect() as conn:
        if conn.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone():
            raise HTTPException(status_code=409, detail="该用户名已被注册")
        if conn.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone():
            raise HTTPException(status_code=409, detail="该邮箱已被注册")

    _verify_code(email, "register", payload.code)

    try:
        with _db_lock, _connect() as conn:
            # 二次检查，避免并发注册绕过
            if conn.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone():
                raise HTTPException(status_code=409, detail="该用户名已被注册")
            if conn.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone():
                raise HTTPException(status_code=409, detail="该邮箱已被注册")

            cur = conn.execute(
                "INSERT INTO users (username, email, password_hash, created_at)"
                " VALUES (?, ?, ?, ?)",
                (username, email, password_hash, now),
            )
            user_id = cur.lastrowid
            row = conn.execute(
                "SELECT id, username, email, created_at FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
    except sqlite3.IntegrityError:
        # 并发注册同名账号时的兜底
        raise HTTPException(status_code=409, detail="该用户名或邮箱已被注册")

    _create_session(response, user_id, remember=False)
    return {"user": _public_user(row)}


@router.post("/login")
def login(payload: LoginIn, request: Request, response: Response):
    client = request.client.host if request.client else "unknown"
    if _fail_count(client) >= FAIL_LIMIT:
        raise HTTPException(status_code=429, detail="尝试次数过多，请 10 分钟后再试")

    account = payload.account.strip()
    with _db_lock, _connect() as conn:
        row = conn.execute(
            "SELECT id, username, email, password_hash, created_at FROM users"
            " WHERE username = ? OR email = ?",
            (account, account.lower()),
        ).fetchone()

    stored = row["password_hash"] if row else _DUMMY_HASH
    ok = verify_password(payload.password, stored)

    if not row or not ok:
        _record_fail(client)
        raise HTTPException(status_code=401, detail="账号或密码不正确")

    _clear_fails(client)
    _create_session(response, row["id"], remember=bool(payload.remember))
    return {"user": _public_user(row)}


@router.post("/logout")
def logout(request: Request, response: Response):
    token = request.cookies.get(COOKIE_NAME)
    if token:
        with _db_lock, _connect() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))
    response.delete_cookie(COOKIE_NAME, path="/")
    return {"msg": "已退出登录"}


@router.post("/send-code")
def send_code(payload: SendCodeIn):
    email = payload.email.strip().lower()
    if not EMAIL_RE.fullmatch(email):
        raise HTTPException(status_code=400, detail="请输入有效的邮箱地址")

    purpose = payload.purpose
    dev_mode = not smtp_configured()
    if dev_mode and os.environ.get("DSS_DEV_CODE", "1").lower() in {"0", "false", "no"}:
        raise HTTPException(status_code=503, detail="未配置邮件服务（SMTP），暂时无法发送验证码")

    now = int(time.time())
    with _db_lock, _connect() as conn:
        user = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
        if purpose == "register" and user:
            raise HTTPException(status_code=409, detail="该邮箱已被注册")
        if purpose == "reset" and not user:
            raise HTTPException(status_code=404, detail="该邮箱尚未注册")

        row = conn.execute(
            "SELECT created_at FROM email_codes WHERE email = ? AND purpose = ?",
            (email, purpose),
        ).fetchone()
        if row and now - row["created_at"] < CODE_RESEND_SECONDS:
            wait = CODE_RESEND_SECONDS - (now - row["created_at"])
            raise HTTPException(status_code=429, detail=f"发送过于频繁，请 {wait} 秒后再试")

        code = f"{secrets.randbelow(1_000_000):06d}"
        conn.execute(
            "INSERT INTO email_codes"
            " (email, purpose, code_hash, attempts, created_at, expires_at)"
            " VALUES (?, ?, ?, 0, ?, ?)"
            " ON CONFLICT(email, purpose) DO UPDATE SET"
            " code_hash = excluded.code_hash, attempts = 0,"
            " created_at = excluded.created_at, expires_at = excluded.expires_at",
            (email, purpose, _hash_code(email, purpose, code), now, now + CODE_TTL_SECONDS),
        )

    result = {
        "sent": True,
        "expires_in": CODE_TTL_SECONDS,
        "cooldown": CODE_RESEND_SECONDS,
    }

    if smtp_configured():
        try:
            send_code_mail(email, code, purpose)
        except Exception:
            with _db_lock, _connect() as conn:
                conn.execute(
                    "DELETE FROM email_codes WHERE email = ? AND purpose = ?",
                    (email, purpose),
                )
            raise HTTPException(status_code=502, detail="验证码邮件发送失败，请稍后再试")
    else:
        # 开发模式：未配置 SMTP 时把验证码直接返回，便于本地演示
        result.update({"dev": True, "code": code})

    return result


@router.post("/reset-password")
def reset_password(payload: ResetIn):
    email = payload.email.strip().lower()
    password = payload.password

    if not EMAIL_RE.fullmatch(email):
        raise HTTPException(status_code=400, detail="请输入有效的邮箱地址")
    if len(password) < 8 or not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
        raise HTTPException(status_code=400, detail="新密码至少 8 位，且需同时包含字母与数字")

    with _db_lock, _connect() as conn:
        user = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
    if not user:
        raise HTTPException(status_code=404, detail="该邮箱尚未注册")

    _verify_code(email, "reset", payload.code)

    password_hash = hash_password(password)
    with _db_lock, _connect() as conn:
        conn.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (password_hash, user["id"]),
        )
        # 重置密码后让所有旧会话失效
        conn.execute("DELETE FROM sessions WHERE user_id = ?", (user["id"],))

    return {"msg": "密码已重置，请使用新密码登录"}


@router.get("/me")
def me(request: Request):
    user = _user_from_request(request)
    if not user:
        raise HTTPException(status_code=401, detail="未登录")
    return {"user": user}
