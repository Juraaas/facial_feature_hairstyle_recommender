import html
import os
import re
from typing import Literal
import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, field_validator
from src import quota
from src.auth import get_current_user
from src.limits import limiter, client_ip
from src.logger import get_logger

log = get_logger(__name__)
router = APIRouter()

CONTACT_TO = os.getenv("CONTACT_TO", "contact@stylizzer.app")
CONTACT_FROM = os.getenv("CONTACT_FROM", "Stylizzer <noreply@mail.stylizzer.app>")

EMAIL_RE = re.compile(r"^[^@\s<>\"',;:]+@[^@\s<>\"',;:]+\.[^@\s<>\"',;:]{2,}$")
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

CATEGORY_LABELS = {
    "general": "Pytanie ogólne",
    "partnership": "Współpraca / salon fryzjerski",
    "technical": "Problem techniczny",
    "billing": "Płatności i kredyty",
    "other": "Inne",
}


def _err(code: str, message: str, status: int) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


class ContactBody(BaseModel):
    name: str = Field(default="", max_length=80)
    email: str = Field(min_length=5, max_length=254)
    category: Literal["general", "partnership", "technical", "billing", "other"] = "general"
    message: str = Field(min_length=10, max_length=3000)
    website: str = Field(default="", max_length=200)
    turnstile_token: str = Field(default="", max_length=4096)
    lang: str = Field(default="pl", max_length=8)

    @field_validator("email")
    @classmethod
    def _valid_email(cls, v: str) -> str:
        v = v.strip()
        if not EMAIL_RE.match(v):
            raise ValueError("invalid email")
        return v


TURNSTILE_URL = "https://challenges.cloudflare.com/turnstile/v0/siteverify"
_ts_client = httpx.Client(timeout=httpx.Timeout(10.0, connect=8.0))


def verify_turnstile(token: str, ip: str) -> str:
    secret = os.getenv("TURNSTILE_SECRET_KEY")
    if not secret:
        return "ok"
    if not token:
        return "failed"
    last = None
    for attempt in range(2):
        try:
            r = _ts_client.post(TURNSTILE_URL, data={"secret": secret, "response": token, "remoteip": ip})
            data = r.json()
            if not data.get("success"):
                log.info("TURNSTILE_REJECTED codes=%s", data.get("error-codes"))
            return "ok" if data.get("success") else "failed"
        except (httpx.ConnectTimeout, httpx.ConnectError) as e:
            last = e
            log.warning("TURNSTILE_CONNECT_RETRY attempt=%s error=%s", attempt + 1, type(e).__name__)
        except Exception:
            log.exception("TURNSTILE_VERIFY_ERROR")
            return "unavailable"
    log.error("TURNSTILE_UNAVAILABLE after retries: %s", type(last).__name__)
    return "unavailable"


@router.post("/contact")
@limiter.limit("3/minute;8/hour")
def contact(request: Request, body: ContactBody, user=Depends(get_current_user)):
    if body.website.strip():                        
        log.info("CONTACT_HONEYPOT")
        return {"ok": True}

    message = CTRL_RE.sub("", body.message).strip()
    name = CTRL_RE.sub("", body.name).strip()
    if len(message) < 10:
        raise _err("INVALID_INPUT", "Message is too short", 422)

    ip = client_ip(request)
    ts = verify_turnstile(body.turnstile_token, ip)
    if ts == "failed":
        raise _err("CAPTCHA_FAILED", "Bot verification failed", 400)
    if ts == "unavailable":
        raise _err("CAPTCHA_UNAVAILABLE", "Verification service is temporarily unavailable", 503)
    if not quota.allow_contact():
        raise _err("CAPACITY_REACHED", "The contact form is temporarily unavailable", 503)

    key = os.getenv("RESEND_API_KEY")
    if not key:
        log.error("CONTACT_NOT_CONFIGURED: RESEND_API_KEY is missing")
        raise _err("MAIL_FAILED", "Could not send the message", 502)

    label = CATEGORY_LABELS[body.category]
    account = f"{user.email} ({user.id})" if user else "niezalogowany"
    header = (
        f"Od: {name or '-'} <{body.email}>\n"
        f"Kategoria: {label}\n"
        f"Konto: {account}\n"
        f"Język: {body.lang}\n"
    )
    text = f"{header}\n{message}\n"
    html_body = (
        '<div style="font-family:Arial,sans-serif;font-size:14px;line-height:1.6;color:#222;">'
        f'<p style="color:#666;font-size:12px;white-space:pre-line;">{html.escape(header)}</p>'
        f'<div style="white-space:pre-wrap;">{html.escape(message)}</div></div>'
    )
    payload = {
        "from": CONTACT_FROM,
        "to": [CONTACT_TO],
        "reply_to": body.email,                      
        "subject": f"[Stylizzer kontakt] {label}", 
        "text": text,
        "html": html_body,
    }

    try:
        r = httpx.post("https://api.resend.com/emails", json=payload,
                       headers={"Authorization": f"Bearer {key}"}, timeout=15)
    except Exception:
        log.exception("CONTACT_SEND_FAILED (network)")
        raise _err("MAIL_FAILED", "Could not send the message", 502)
    if r.status_code >= 300:
        log.error("CONTACT_SEND_FAILED status=%s body=%s", r.status_code, r.text[:200])
        raise _err("MAIL_FAILED", "Could not send the message", 502)

    log.info("CONTACT_SENT category=%s length=%s logged_in=%s", body.category, len(message), bool(user))
    return {"ok": True}