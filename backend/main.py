import asyncio
import base64
import os
import threading
from typing import Literal, Optional
import cv2
import numpy as np
import pandas as pd
import io
import time
import sentry_sdk
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException, Query, Form, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from huggingface_hub import hf_hub_download
from pydantic import BaseModel, Field
from slowapi.errors import RateLimitExceeded
from starlette.middleware.base import BaseHTTPMiddleware
from src.auth import require_auth, get_current_user, get_supabase
from src.color_recommender import analyze_skin_tone
from src.exceptions import INVALID_IMAGE, NO_FACE_DETECTED, INTERNAL_ERROR
from src.feedback import save_session, save_vote
from src.hair_classifier import estimate_hair_length
from src.landmarks import FaceLandmarkDetector
from src.logger import get_logger
from src.payments import router as payments_router
from src.pipeline import run_pipeline
from src.style_generator import generate_preview, STYLE_PROMPTS_MALE, STYLE_PROMPTS_FEMALE, COLOR_PROMPTS
from src.transformation_estimator import estimate_transformation
from uuid import UUID, uuid4
from src.generations import start_generation, finish_generation, daily_limit_reached
from src.limits import limiter
from src.account import router as account_router
from src.admin import router as admin_router
from src.limits import limiter, client_ip
from src import billing, quota
from src.contact import router as contact_router

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "face_landmarker.task")
DEBUG_ENABLED = os.getenv("DEBUG_ENDPOINTS") == "1"
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", "https://stylizzer.vercel.app").split(",")
    if o.strip()
]
MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_PIXELS = 40_000_000
HAIR_TYPES = {"straight", "wavy", "curly", "coily"}
LIMITED_STYLES = 1
LIMITED_COLORS = 1
CRITICAL_KEYS = ("REFUND_FAILED", "PAYMENT_UNPROCESSABLE")

log = get_logger(__name__)

_detector = None
_norms = None
_female_norms = None
_model_lock = threading.Lock()

class VoteBody(BaseModel):
    style_name: str = Field(min_length=1, max_length=80)
    vote: Literal["up", "down"]
    features: dict[str, float] = Field(default_factory=dict, max_length=30)
    gender: Literal["Man", "Woman", ""] = ""

class FeedbackBody(BaseModel):
    features: dict[str, float] = Field(default_factory=dict, max_length=30)
    quality_score: float = Field(ge=0, le=1)
    top_styles: list[dict] = Field(default_factory=list, max_length=5)
    rating: Optional[float] = Field(default=None, ge=0.5, le=5)
    comment: str = Field(default="", max_length=1000)

class PreviewRatingBody(BaseModel):
    style_name: str = Field(min_length=1, max_length=80)
    color_id: Literal["natural", "blonde", "dark", "black", "auburn"]
    gender: Literal["Man", "Woman"]
    rating: Literal["good", "bad"]
    generation_id: Optional[UUID] = None


def get_detector():
    global _detector
    if _detector is None:
        _detector = FaceLandmarkDetector(model_path=MODEL_PATH)
    return _detector

HF_NORMS_REPO = "juras3k/hairstyle-norms"

def get_norms():
    global _norms, _female_norms
    if _norms is None:
        token = os.getenv("HF_TOKEN")
        if not token:
            raise RuntimeError("Missing HF_TOKEN environment variable")

        male_path = hf_hub_download(
            repo_id=HF_NORMS_REPO,
            filename="male_norms_v3.csv",
            repo_type="dataset",
            token=token,
        )
        female_path = hf_hub_download(
            repo_id=HF_NORMS_REPO,
            filename="female_norms_v3.csv",
            repo_type="dataset",
            token=token,
        )
        _norms = pd.read_csv(male_path, index_col=0)
        _female_norms = pd.read_csv(female_path, index_col=0)
    return _norms, _female_norms


def get_gender(img):
    from src.gender import detect_gender
    return detect_gender(img) or "Unknown"


def preprocess_image(contents: bytes, target: int = 512) -> Optional[np.ndarray]:
    try:
        with Image.open(io.BytesIO(contents)) as im:
            if im.width * im.height > MAX_PIXELS:
                return None
    except Exception:
        return None
    arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    oh, ow = img.shape[:2]
    side = min(oh, ow)
    y0 = (oh - side) // 2
    x0 = (ow - side) // 2
    crop = img[y0:y0+side, x0:x0+side]
    return cv2.resize(crop, (target, target), interpolation=cv2.INTER_LANCZOS4)


def validate_image_bytes(contents: bytes) -> bool:
    return contents[:2] == b"\xff\xd8" or contents[:4] == b"\x89PNG"


def http_error(code: str, message: str, status: int = 422) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


def norm_lang(lang: str) -> str:
    return "pl" if (lang or "").lower().startswith("pl") else "en"


def limit_response(resp: dict) -> dict:
    out = dict(resp)
    out["face_analysis"] = {"pl": [], "en": []}
    out["face_analysis_locked"] = True
    out["fade_locked"] = bool(resp.get("fade_recommendation"))
    out["fade_recommendation"] = None

    def trim(lst):
        return [dict(s) for s in lst[:LIMITED_STYLES]]

    styles = resp["styles"]
    if isinstance(styles, dict):
        total = len(next(iter(styles.values()), []))
        out["styles"] = {k: trim(v) for k, v in styles.items()}
    else:
        total = len(styles)
        out["styles"] = trim(styles)
    out["locked_styles"] = max(0, total - LIMITED_STYLES)

    locked_colors = 0
    color = resp.get("color_recommendation")
    if color:
        color = dict(color)
        all_colors = color.get("colors") or []
        color["colors"] = all_colors[:LIMITED_COLORS]
        locked_colors = max(0, len(all_colors) - LIMITED_COLORS)
        out["color_recommendation"] = color
    out["locked_colors"] = locked_colors
    return out


def save_analysis(user, traits, recs, gender, analysis_id=None, update_existing=False, top_n=3):
    try:
        all_styles = recs["all_styles"]
        styles_list = all_styles.get("pl", []) if isinstance(all_styles, dict) else all_styles
        top = [
            {"name": s.get("name"), "score": s.get("display_score", 0)}
            for s in styles_list[:top_n]
        ]
        row = {"traits": traits, "top_styles": top, "gender": gender}
        sb = get_supabase()
        if update_existing and analysis_id:
            sb.table("analyses").update(row).eq("id", analysis_id).eq("user_id", str(user.id)).execute()
            return analysis_id
        new_id = analysis_id or str(uuid4())
        sb.table("analyses").insert({**row, "id": new_id, "user_id": str(user.id)}).execute()
        return new_id
    except Exception:
        log.exception("Failed to save analysis")
        return None

def scrub_event(event, hint):
    req = event.get("request") or {}
    for k in ("headers", "cookies", "data", "query_string"):
        req.pop(k, None)
    event.pop("user", None)

    logentry = event.get("logentry") or {}
    text = " ".join(str(x) for x in (event.get("message"), logentry.get("message"), logentry.get("formatted")) if x)
    if any(k in text for k in CRITICAL_KEYS):
        event["fingerprint"] = ["critical", uuid4().hex]
    return event


if os.getenv("SENTRY_DSN"):
    sentry_sdk.init(
        dsn=os.environ["SENTRY_DSN"],
        environment=os.getenv("APP_ENV", "production"),
        send_default_pii=False,
        max_request_body_size="never",
        traces_sample_rate=0.0,
        before_send=scrub_event,
    )

app = FastAPI(
    docs_url="/docs" if DEBUG_ENABLED else None,
    redoc_url=None,
    openapi_url="/openapi.json" if DEBUG_ENABLED else None,
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

app.add_middleware(SecurityHeadersMiddleware)
app.include_router(payments_router)
app.include_router(account_router)
app.include_router(admin_router)
app.include_router(contact_router)
app.state.limiter = limiter
app.mount("/images", StaticFiles(directory=os.path.join(BASE_DIR, "images")), name="images")


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code=429,
        content={"code": "RATE_LIMITED", "message": "Too many requests - try again later"},
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.head("/health")
def health_head():
    return Response(status_code=200)


@app.get("/")
def root():
    return {"status": "ok", "service": "stylizzer-api"}


@app.head("/")
def root_head():
    return Response(status_code=200)


@app.post("/analyse")
@limiter.limit("5/minute")
def analyse(request: Request,
            file: UploadFile = File(...),
            lang: str = Query("pl"),
            gender: str = Query(None),
            full: bool = Query(False),                    
            analysis_id: Optional[UUID] = Query(None),
            debug: bool = Query(False),
            compact_debug: bool = Query(False),
            user = Depends(get_current_user)):
    lang = norm_lang(lang)
    uid = str(user.id) if user else None
    charged = None
    try:
        contents = file.file.read(MAX_FILE_SIZE + 1)
        if len(contents) > MAX_FILE_SIZE:
            raise http_error("FILE_TOO_LARGE", "File too large - max 10MB", 400)
        if not validate_image_bytes(contents):
            raise http_error("INVALID_IMAGE", "Only JPEG and PNG files are accepted", 400)
        img = preprocess_image(contents, target=512)
        if img is None:
            raise http_error(INVALID_IMAGE, "Could not decode image - try a JPG or PNG file", status=400)

        
        fix_possible = bool(
            user and full and analysis_id and gender in ("Man", "Woman")
            and billing.can_gender_fix(uid, str(analysis_id))
        )
        may_be_full = bool(
            user and full
            and (fix_possible or billing.get_balance(uid) >= billing.COSTS["analysis"])
        )

        if not may_be_full:
            allowed, code = quota.allow_limited_analysis(uid, client_ip(request))
            if not allowed:
                raise http_error(code, "Daily limit reached for analyses without a paid result", 429)

        with _model_lock:
            detector = get_detector()
            norms, female_norms = get_norms()
            detected = get_gender(img)
            final_gender = gender if gender in ("Man", "Woman") else (detected if detected in ("Man", "Woman") else "Man")
            result = run_pipeline(
                img, detector, gender=final_gender, lang=lang, debug_rules=False, use_llm=may_be_full,
            )

        landmarks, features, traits, scores, recs, quality, hair_mask = result
        if landmarks is None:
            code = getattr(quality, "blocking_code", None) or NO_FACE_DETECTED
            message = getattr(quality, "blocking", None) or "No face detected"
            raise http_error(code, message)
        
        selected_norms = female_norms if final_gender == "Woman" else norms

        color_rec = None
        try:
            color_rec = analyze_skin_tone(img, hair_mask)
        except Exception:
            print(f"Color recommendation error")
        
        response = {
            "gender": final_gender,
            "features": features,
            "traits": traits,
            "quality": {
                "score": quality.score,
                "warnings": quality.warnings,
                "hair_coverage": traits.get("coverage", 0.05),
            },
            "face_analysis": recs["face_analysis"],
            "styles": recs["all_styles"],
            "norms": {
                feat: {
                    "p5": float(selected_norms.loc["p5", feat]),
                    "p95": float(selected_norms.loc["p95", feat]),
                    "mean": float(selected_norms.loc["mean", feat]),
                }
                for feat in features.keys()
                if feat in selected_norms.columns
            },
            "fade_recommendation": recs.get("fade_recommendation"),
            "color_recommendation": color_rec,
        }

        if DEBUG_ENABLED and (debug or compact_debug):
            from src.debug_payload import build_debug_payload
            payload = build_debug_payload(recs, scores, lang, compact=compact_debug)
            response["debug"] = payload
            if compact_debug:
                response["styles"] = payload["compact_ranking"]

        access, saved_id, balance, reused = "limited", None, None, False

        if user and full:
            if (gender in ("Man", "Woman") and analysis_id
                    and billing.claim_gender_fix(uid, str(analysis_id))):
                access, saved_id, reused = "full", str(analysis_id), True   
            else:
                new_id = str(uuid4())
                bal = billing.spend(uid, "analysis", "analysis", new_id)
                if bal >= 0:
                    access, saved_id, balance = "full", new_id, bal
                    charged = new_id

        if user:
            saved_id = save_analysis(user, traits, recs, final_gender,
                                     analysis_id=saved_id, update_existing=reused,
                                     top_n=3 if access == "full" else LIMITED_STYLES) or saved_id
            if balance is None:
                balance = billing.get_balance(uid)

        if access == "limited":
            response = limit_response(response)
        response["access"] = access
        response["analysis_id"] = saved_id if access == "full" else None
        response["credits"] = balance
        response["analysis_cost"] = billing.COSTS["analysis"]
        if user and full and access == "limited":
            response["reason"] = "NO_CREDITS"

        return response
    except HTTPException:
        raise
    except Exception:
        log.exception("Unexpected error in /analyse")
        if charged:
            try:
                billing.grant(uid, billing.COSTS["analysis"], "refund_failed",
                              "analysis", charged, "auto refund")
            except Exception:
                log.error("REFUND_FAILED analysis=%s", charged, exc_info=True)
        raise http_error(INTERNAL_ERROR, "Something went wrong - please try again", status=500)


@app.post("/vote")
@limiter.limit("30/minute")
async def vote(request: Request, body: VoteBody):
    try:
        save_vote(body.style_name, body.vote, body.features, body.gender)
    except Exception:
        log.exception("Could not save vote")
        raise http_error(INTERNAL_ERROR, "Could not save vote", 500)
    return {"ok": True}


@app.post("/feedback")
@limiter.limit("5/minute")
async def feedback(request: Request, body: FeedbackBody):
    try:
        save_session(
            body.features,
            body.quality_score,
            {"top_styles": body.top_styles},
            rating=body.rating,
            comment=body.comment,
        )
    except Exception:
        log.exception("Could not save feedback")
        raise http_error(INTERNAL_ERROR, "Could not save feedback", 500)
    return {"ok": True}


@app.post("/preview-rating")
@limiter.limit("10/minute")
def preview_rating(request: Request, body: PreviewRatingBody, user=Depends(require_auth)):
    try:
        sb = get_supabase()
        gen_id = None
        if body.generation_id:
            owned = (
                sb.table("generations").select("id")
                .eq("id", str(body.generation_id)).eq("user_id", str(user.id))
                .limit(1).execute()
            )
            gen_id = str(body.generation_id) if owned.data else None
        sb.table("preview_ratings").insert({
            "user_id": str(user.id),
            "style_name": body.style_name,
            "color_id": body.color_id,
            "gender": body.gender,
            "rating": body.rating,
            "generation_id": gen_id,
        }).execute()
    except Exception:
        log.exception("Preview rating error")
    return {"ok": True}


@app.post("/style-preview")
@limiter.limit("3/minute")
async def style_preview(
    request: Request,
    file: UploadFile = File(...),
    style_name: str = Form(..., max_length=80),
    color_id: str = Form("natural"),
    gender: Literal["Man", "Woman"] = Form("Man"),
    hair_type: str = Form(None),
    hair_coverage: float = Form(0.05, ge=0, le=1),
    lang: str = Form("pl"),
    user = Depends(require_auth),
):
    lang = norm_lang(lang)
    uid = str(user.id)

    prompts = STYLE_PROMPTS_FEMALE if gender == "Woman" else STYLE_PROMPTS_MALE
    if style_name not in prompts or color_id not in COLOR_PROMPTS:
        raise http_error("INVALID_INPUT", "Unknown style or color", 400)
    hair_type = hair_type if hair_type in HAIR_TYPES else None

    try:
        contents = await file.read(MAX_FILE_SIZE + 1)
        if len(contents) > MAX_FILE_SIZE:
            raise http_error("FILE_TOO_LARGE", "File too large - max 10MB", 400)
        if not validate_image_bytes(contents):
            raise http_error("INVALID_IMAGE", "Only JPEG and PNG files are accepted", 400)
        
        img = preprocess_image(contents)
        if img is None:
            raise http_error("INVALID_IMAGE", "Cannot decode image", 400)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            raise http_error("INVALID_IMAGE", "Cannot encode image", 400)
        processed_bytes = buf.tobytes()

        if await asyncio.to_thread(billing.get_balance, uid) < billing.COSTS["preview"]:
            raise http_error("INSUFFICIENT_CREDITS", "Not enough credits", 402)

        if await asyncio.to_thread(daily_limit_reached):
            raise http_error("CAPACITY_REACHED", "Daily capacity reached - try again tomorrow", 503)

        gen_id = await asyncio.to_thread(start_generation, uid, style_name, color_id, gender)
        if not gen_id:
            raise http_error("SERVICE_UNAVAILABLE", "Cannot start generation right now", 503)

        balance = await asyncio.to_thread(billing.spend, uid, "preview", "generation", gen_id)
        if balance < 0:
            await asyncio.to_thread(finish_generation, gen_id, "failed", "INSUFFICIENT_CREDITS", 0)
            raise http_error("INSUFFICIENT_CREDITS", "Not enough credits", 402)

        t0 = time.perf_counter()
        try:
            preview_bytes, transformation = await asyncio.gather(
                generate_preview(processed_bytes, style_name, color_id, gender),
                asyncio.to_thread(
                    estimate_transformation,
                    current_length=estimate_hair_length(hair_coverage),
                    current_hair_type=hair_type or "straight",
                    target_style=style_name,
                    color_change=color_id,
                    gender=gender,
                    lang=lang,
                ),
            )
        except Exception:
            ms = int((time.perf_counter() - t0) * 1000)
            await asyncio.to_thread(billing.refund_generation, gen_id)
            await asyncio.to_thread(finish_generation, gen_id, "failed", "GENERATION_FAILED", ms)
            raise

        ms = int((time.perf_counter() - t0) * 1000)
        await asyncio.to_thread(finish_generation, gen_id, "succeeded", None, ms)

        return {
            "image_b64": base64.b64encode(preview_bytes).decode(),
            "transformation": transformation,
            "generation_id": gen_id,
            "credits": balance,
        }
        
    except HTTPException:
        raise
    except Exception:
        log.exception("Preview generation failed")
        raise http_error(INTERNAL_ERROR, "Preview generation failed", 500)


@app.get("/history")
async def get_history(user=Depends(require_auth)):
    try:
        data = (
            get_supabase().table("analyses")
            .select("id, traits, top_styles, gender, created_at")
            .eq("user_id", str(user.id))
            .order("created_at", desc=True)
            .limit(20)
            .execute()
        )
        return {"analyses": data.data}
    except Exception:
        log.exception("History error")
        return {"analyses": []}


@app.delete("/history/{analysis_id}")
async def delete_analysis(analysis_id: str, user=Depends(require_auth)):
    try:
        (
            get_supabase().table("analyses")
            .delete()
            .eq("id", analysis_id)
            .eq("user_id", str(user.id))
            .execute()
        )
        return {"ok": True}
    except Exception:
        log.exception("Delete error")
        raise http_error(INTERNAL_ERROR, "Delete failed", 500)


@app.get("/me")
@limiter.limit("60/minute")
def me(request: Request, user=Depends(require_auth)):
    uid = str(user.id)
    billing.ensure_signup_bonus(uid, user.email)
    is_admin = False
    try:
        r = get_supabase().table("profiles").select("is_admin").eq("id", uid).limit(1).execute().data
        is_admin = bool(r and r[0].get("is_admin"))
    except Exception:
        log.exception("me: is_admin lookup failed")
    return {
        "credits": billing.get_balance(uid),
        "costs": billing.COSTS,
        "packs": billing.list_packs(),
        "is_admin": is_admin,
    }