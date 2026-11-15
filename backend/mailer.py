"""验证码邮件发送。

默认不配置 SMTP，走“开发模式”：接口直接返回验证码，方便本地演示。
生产环境配置以下环境变量后会自动改为真实发信：
    DSS_SMTP_HOST / DSS_SMTP_PORT / DSS_SMTP_USER / DSS_SMTP_PASS / DSS_SMTP_FROM
"""

from __future__ import annotations

import os
import smtplib
import ssl
from email.message import EmailMessage

SUBJECTS = {
    "register": "HEIT-DSS 注册验证码",
    "reset": "HEIT-DSS 重置密码验证码",
}


def smtp_configured() -> bool:
    return bool(os.environ.get("DSS_SMTP_HOST"))


def send_code(to: str, code: str, purpose: str) -> None:
    """发送验证码邮件；未配置 SMTP 时由调用方处理开发模式。"""
    host = os.environ.get("DSS_SMTP_HOST")
    if not host:
        return

    port = int(os.environ.get("DSS_SMTP_PORT", "465"))
    user = os.environ.get("DSS_SMTP_USER", "")
    password = os.environ.get("DSS_SMTP_PASS", "")
    sender = os.environ.get("DSS_SMTP_FROM") or user or "no-reply@localhost"
    use_ssl = os.environ.get("DSS_SMTP_SSL", "1").lower() not in {"0", "false", "no"}

    msg = EmailMessage()
    msg["Subject"] = SUBJECTS.get(purpose, "HEIT-DSS 验证码")
    msg["From"] = sender
    msg["To"] = to
    msg.set_content(
        f"你的验证码是：{code}\n\n"
        "10 分钟内有效。如果不是你本人操作，请忽略这封邮件。"
    )

    context = ssl.create_default_context()
    if use_ssl:
        with smtplib.SMTP_SSL(host, port, context=context, timeout=15) as server:
            if user:
                server.login(user, password)
            server.send_message(msg)
    else:
        with smtplib.SMTP(host, port, timeout=15) as server:
            server.starttls(context=context)
            if user:
                server.login(user, password)
            server.send_message(msg)
