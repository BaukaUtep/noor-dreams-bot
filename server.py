# server.py (IMPROVED VERSION - Optimized for High Web Traffic)
import hashlib
import logging
import os
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

# Import from bot.py
from bot import interpret, interpret_teaser
import usage_gate

# ===== CONFIGURATION =====
# Web API gets MORE traffic than Telegram bot
MAX_MESSAGE_LENGTH = 500
MIN_MESSAGE_LENGTH = 3

# Rate limiting - more generous since web is primary channel
WEB_RATE_LIMIT = "30/minute"  # 30 requests per minute per IP (was 10)
# This allows 1 request every 2 seconds, good for legitimate users
# Adjust if needed: "60/minute" = 1 per second, "20/minute" = 1 per 3 seconds

# ===== LOGGING SETUP =====
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('server.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ===== RATE LIMITER =====
def get_client_ip(request: Request) -> str:
    """Real client IP behind Render + Cloudflare.

    Without this every user looks like the proxy IP (shared rate limit / shared guest
    quota). Cloudflare overwrites CF-Connecting-IP, so it cannot be spoofed by a client
    that goes through Cloudflare; otherwise fall back to the first X-Forwarded-For hop,
    then to the socket peer."""
    h = request.headers
    ip = (h.get("cf-connecting-ip") or "").strip()
    if not ip:
        ip = (h.get("x-forwarded-for") or "").split(",")[0].strip()
    if not ip:
        ip = request.client.host if request.client else "unknown"
    return ip[:64]


def ip_tag(ip: str) -> str:
    """Short salted hash for logs (no raw IPs in logs)."""
    salt = os.getenv("GUEST_HASH_SALT", "dw-guest")
    return hashlib.sha256(f"log|{salt}|{ip}".encode()).hexdigest()[:8]


limiter = Limiter(key_func=lambda request: ip_tag(get_client_ip(request)))  # hashed: slowapi logs the key
# /docs, /redoc and /openapi.json are disabled in production. Set ENABLE_DOCS=1 to turn on.
_DOCS_ON = os.getenv("ENABLE_DOCS", "0") == "1"
app = FastAPI(
    title="DreamWisdom API",
    docs_url="/docs" if _DOCS_ON else None,
    redoc_url="/redoc" if _DOCS_ON else None,
    openapi_url="/openapi.json" if _DOCS_ON else None,
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# ===== CORS MIDDLEWARE =====
# Only allow specific domains
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "https://dreamwisdom-firebase-46707352.web.app",
        "https://dreamwisdom-firebase-46707352.firebaseapp.com",
        "https://dream-wisdom.com",
        "https://www.dream-wisdom.com",
        # Firebase Hosting of the live site project (preview / default domains)
        "https://dream-wisdom-d12c9.web.app",
        "https://dream-wisdom-d12c9.firebaseapp.com",
    ],
    # More specific regex - only your exact Firebase project
    allow_origin_regex=r"^https://dreamwisdom-firebase-46707352-[a-z0-9]+\.(web\.app|firebaseapp\.com)$",
    allow_methods=["GET", "POST"],
    # Authorization: the website sends the Firebase ID token to /api/app/interpret
    allow_headers=["Content-Type", "Accept", "Authorization"],
    allow_credentials=False,
    max_age=86400,
)

# ===== REQUEST MODELS =====
class QueryBody(BaseModel):
    message: str
    # Website only: client-side free counter is exhausted -> return a locked teaser
    # (unless the user is premium or has purchased credits). Ignored by /api/interpret.
    teaser: bool = False

    @validator('message')
    def validate_message(cls, v):
        # Strip whitespace
        v = v.strip()

        # Check length
        if len(v) < MIN_MESSAGE_LENGTH:
            raise ValueError(f'Dream too short (minimum {MIN_MESSAGE_LENGTH} characters)')
        if len(v) > MAX_MESSAGE_LENGTH:
            raise ValueError(f'Dream too long (maximum {MAX_MESSAGE_LENGTH} characters)')

        # Check if it's only whitespace or repeated characters (spam detection)
        if len(set(v.replace(' ', ''))) < 3:
            raise ValueError('Invalid dream text')

        return v

# ===== METRICS (optional - helps you understand usage) =====
request_count = 0
error_count = 0

# ===== ENDPOINTS =====
@app.get("/")
def root():
    """Root endpoint"""
    return {
        "service": "DreamWisdom API",
        "status": "running",
        "endpoints": {
            "health": "/health",
            "interpret_post": "/api/interpret (POST)"
        }
    }

@app.get("/health")
def health():
    """Health check endpoint"""
    return {
        "status": "ok",
        "service": "DreamWisdom API",
        "version": "1.2.0",
        "requests_processed": request_count,
        "errors": error_count
    }

@app.post("/api/interpret")
@limiter.limit(WEB_RATE_LIMIT)  # 30 requests per minute (primary channel)
async def api_interpret_post(request: Request, body: QueryBody):
    """
    Interpret a dream using POST method (TEXT ONLY)

    Model: gpt-6-luna (text-only, no images or voice)
    Rate limit: 30 requests per minute per IP
    Max message length: 500 characters

    Example:
    {
        "message": "I dreamed of flying birds over blue water"
    }
    """
    global request_count, error_count

    client_ip = get_client_ip(request)
    tag = ip_tag(client_ip)
    logger.info(f"POST /api/interpret ip={tag} length={len(body.message)}")

    # Phase 2 (after the website moved to /api/app/interpret): meter the legacy anonymous
    # endpoint with the same per-IP guest quota. Off by default so old app builds (<= vc29)
    # keep working until LEGACY_INTERPRET_GATE=1 is set on Render.
    legacy_res = None
    if os.getenv("LEGACY_INTERPRET_GATE", "0") == "1":
        try:
            legacy_res = await run_in_threadpool(usage_gate.reserve, None, client_ip)
        except usage_gate.GateError as e:
            return JSONResponse(status_code=e.status, content={"code": e.code, "detail": e.detail})

    try:
        # interpret() is blocking (OpenAI/Pinecone): keep it off the event loop
        answer = await run_in_threadpool(interpret, body.message)
        request_count += 1
        logger.info(f"Success ip={tag}")
        return {"answer": answer}

    except ValueError as e:
        # Client error (invalid input)
        error_count += 1
        if legacy_res:
            await run_in_threadpool(usage_gate.refund, legacy_res)
        logger.warning(f"Validation error ip={tag}: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))

    except Exception as e:
        # Server error (OpenAI/Pinecone issue)
        error_count += 1
        if legacy_res:
            await run_in_threadpool(usage_gate.refund, legacy_res)
        logger.error(f"Server error ip={tag}: {type(e).__name__}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Unable to interpret your dream right now. Please try again in a moment."
        )

@app.post("/api/app/interpret")
@limiter.limit(WEB_RATE_LIMIT)
async def api_app_interpret(request: Request, body: QueryBody):
    """
    Mobile-app endpoint with a SERVER-SIDE free limit (cannot be reset by reinstalling).

    Authorization: Bearer <Firebase ID token>  -> counted per uid.
    No token -> counted per client IP (guest).
    Responses: 200 {"answer"} | 200 {"answer": verdict, "locked": true, "tone"} (teaser) | 401 {"code":"auth_invalid"} | 402 {"code":"limit_reached"}
               | 429 {"code":"daily_cap"|"rate_limited"} | 400 | 500
    /api/interpret (used by the website) is unchanged.
    """
    global request_count, error_count
    client_ip = get_client_ip(request)
    tag = ip_tag(client_ip)
    try:
        res = await run_in_threadpool(
            usage_gate.reserve, request.headers.get("authorization"), client_ip, None, body.teaser
        )
    except usage_gate.GateError as e:
        return JSONResponse(status_code=e.status, content={"code": e.code, "detail": e.detail})

    try:
        if res.locked:
            # Over the free limit: short verdict only; the full answer is never generated here.
            t = await run_in_threadpool(interpret_teaser, body.message)
            request_count += 1
            return {"answer": t["verdict"], "locked": True, "tone": t["tone"],
                    "code": "limit_reached", "premium": False}
        # interpret() is blocking (OpenAI/Pinecone): keep it off the event loop
        answer = await run_in_threadpool(interpret, body.message)
        request_count += 1
        out = {"answer": answer, "premium": res.premium}
        if res.credit:
            out["credit_used"] = True
            out["credits_left"] = res.credits_left
        return out
    except ValueError as e:
        error_count += 1
        await run_in_threadpool(usage_gate.refund, res)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        error_count += 1
        await run_in_threadpool(usage_gate.refund, res)
        logger.error(f"App interpret error ip={tag}: {type(e).__name__}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Unable to interpret your dream right now. Please try again in a moment."
        )

# ===== STARTUP/SHUTDOWN EVENTS =====
@app.on_event("startup")
async def startup_event():
    logger.info("=" * 60)
    logger.info("DreamWisdom API Started")
    logger.info("=" * 60)
    logger.info(f"Rate limit: {WEB_RATE_LIMIT} per IP")
    logger.info(f"Message length: {MIN_MESSAGE_LENGTH}-{MAX_MESSAGE_LENGTH} chars")
    logger.info(f"Model: gpt-6-luna (text-only)")
    logger.info("=" * 60)

@app.on_event("shutdown")
async def shutdown_event():
    logger.info("=" * 60)
    logger.info("DreamWisdom API Shutting Down")
    logger.info(f"Total requests processed: {request_count}")
    logger.info(f"Total errors: {error_count}")
    logger.info("=" * 60)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
