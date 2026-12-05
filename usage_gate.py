"""
Server-side free-usage gate for the mobile app's AI dream bot.

Used ONLY by POST /api/app/interpret (see server.py). The existing /api/interpret that the
website's BotChat calls is left untouched (anonymous, per-IP slowapi limit), so the website
keeps working.

Flow per request:
  1. Verify the Firebase ID token (Authorization: Bearer <idToken>) -> uid.
     No token -> guest, metered per hashed client IP (GUEST_DAILY_LIMIT, default 3).
  2. Atomically reserve one use in botUsage/{uid} (rolling 24 h window, like the app).
       count < FREE_LIMIT                -> allowed (free try)
       else premium?                     -> allowed up to PREMIUM_DAILY_CAP (anti-abuse)
       else                              -> 402 limit_reached
  3. If the OpenAI call then fails, the reservation is refunded.

Premium = Firestore users/{uid}.isPremium (or premium.active, meta/billing premium|active:
the same reads the app does) OR an active RevenueCat entitlement `dream_wisdom_premium`
(REST v1, REVENUECAT_SECRET_KEY). The app logs RevenueCat in with the Firebase uid, so
RevenueCat's app_user_id == uid.

Firestore use: reads users/{uid} (+ users/{uid}/meta/billing), reads/writes botUsage/ and,
for one-time purchases, decrements users/{uid}/meta/billing.credits (credited by the Paddle
webhook). Over-limit website requests may get a locked "teaser" (see TEASER_* below).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Optional, Protocol

import requests

logger = logging.getLogger("usage_gate")

WINDOW_SECONDS = 24 * 60 * 60
FREE_LIMIT = int(os.getenv("FREE_BOT_LIMIT", "1"))  # same as app FREE_BOT_INTERPRETS
GUEST_DAILY_LIMIT = int(os.getenv("GUEST_DAILY_LIMIT", "3"))
PREMIUM_DAILY_CAP = int(os.getenv("PREMIUM_DAILY_CAP", "100"))
ENTITLEMENT_ID = os.getenv("REVENUECAT_ENTITLEMENT_ID", "dream_wisdom_premium")
FIREBASE_PROJECT_ID = os.getenv("FIREBASE_PROJECT_ID", "dream-wisdom-d12c9")
FAIL_OPEN = os.getenv("USAGE_GATE_FAIL_OPEN", "1") == "1"
# Website funnel: over-limit users get a short server-generated verdict ("teaser") instead of a
# hard 402. Only when the client asks for it (body.teaser=true, website) or TEASER_ON_LIMIT=1.
# Keep TEASER_ON_LIMIT=0 while old app builds (which do not know `locked`) are in use.
TEASER_ON_LIMIT = os.getenv("TEASER_ON_LIMIT", "0") == "1"
TEASER_DAILY_CAP = int(os.getenv("TEASER_DAILY_CAP", "10"))  # cheap anti-abuse cap per key
# One-time purchases: users/{uid}/meta/billing.credits (Admin-only doc, clients cannot write).
CREDITS_ENABLED = os.getenv("CREDITS_ENABLED", "1") == "1"
ENFORCE = os.getenv("USAGE_GATE_ENFORCE", "0") == "1"  # default 0 = log only (dry run); set 1 to enforce
PREMIUM_CACHE_SECONDS = 60


class GateError(Exception):
    def __init__(self, status: int, code: str, detail: str):
        super().__init__(detail)
        self.status, self.code, self.detail = status, code, detail


@dataclass
class Reservation:
    key: str          # botUsage doc id
    premium: bool
    count: int
    reserved: bool    # False when gate is disabled / failed open
    credit: bool = False       # paid with one purchased credit (refund -> credit back)
    credits_left: Optional[int] = None
    locked: bool = False       # over limit: return a teaser verdict only, not the full answer


class Store(Protocol):
    def reserve(self, key: str, limit_free: int, now: float) -> tuple[bool, int]:
        """Atomically: roll the window if expired, then if count < limit_free increment and
        return (True, newcount) else return (False, count)."""

    def force_increment(self, key: str, cap: int, now: float) -> tuple[bool, int]:
        """Increment if count < cap (premium path). Returns (ok, count)."""

    def refund(self, key: str, now: float) -> None: ...

    def consume_credit(self, uid: str) -> tuple[bool, int]:
        """Atomically decrement users/{uid}/meta/billing.credits if > 0. Returns (ok, left)."""

    def refund_credit(self, uid: str) -> None: ...


# ---------------------------------------------------------------- Firestore backend
class FirestoreStore:
    def __init__(self, db):
        from firebase_admin import firestore as fs  # noqa: F401
        self.db = db
        self.fs = fs

    def _ref(self, key: str):
        return self.db.collection("botUsage").document(key)

    def _txn(self, key: str, now: float, fn):
        fs = self.fs
        ref = self._ref(key)

        @fs.transactional
        def run(txn):
            snap = ref.get(transaction=txn)
            data = snap.to_dict() if snap.exists else {}
            start = float(data.get("windowStart", 0) or 0)
            count = int(data.get("count", 0) or 0)
            if not start or now - start >= WINDOW_SECONDS:
                start, count = now, 0
            result, new_count = fn(count)
            txn.set(ref, {"windowStart": start, "count": new_count, "updatedAt": now})
            return result, new_count

        return run(self.db.transaction())

    def reserve(self, key, limit_free, now):
        def fn(c):
            return (True, c + 1) if c < limit_free else (False, c)
        return self._txn(key, now, fn)

    def force_increment(self, key, cap, now):
        def fn(c):
            return (True, c + 1) if c < cap else (False, c)
        return self._txn(key, now, fn)

    def refund(self, key, now):
        def fn(c):
            return True, max(0, c - 1)
        self._txn(key, now, fn)

    def _billing_ref(self, uid: str):
        return self.db.collection("users").document(uid).collection("meta").document("billing")

    def consume_credit(self, uid):
        fs = self.fs
        ref = self._billing_ref(uid)

        @fs.transactional
        def run(txn):
            snap = ref.get(transaction=txn)
            credits = int((snap.to_dict() or {}).get("credits", 0) or 0) if snap.exists else 0
            if credits <= 0:
                return False, 0
            txn.set(ref, {"credits": credits - 1, "creditsUpdatedAt": time.time()}, merge=True)
            return True, credits - 1

        return run(self.db.transaction())

    def refund_credit(self, uid):
        from google.cloud.firestore import Increment  # type: ignore
        self._billing_ref(uid).set({"credits": Increment(1)}, merge=True)


# ---------------------------------------------------------------- init (lazy)
_lock = threading.Lock()
_ready = False
_db = None
_store: Optional[Store] = None


def _init_firebase() -> None:
    """Initialise firebase_admin once. Credentials: FIREBASE_SERVICE_ACCOUNT_JSON (the JSON
    text) or Google Application Default Credentials."""
    global _ready, _db, _store
    with _lock:
        if _ready:
            return
        import firebase_admin
        from firebase_admin import credentials, firestore

        raw = os.getenv("FIREBASE_SERVICE_ACCOUNT_JSON", "").strip()
        if raw:
            cred = credentials.Certificate(json.loads(raw))
        else:
            cred = credentials.ApplicationDefault()
        if not firebase_admin._apps:
            firebase_admin.initialize_app(cred, {"projectId": FIREBASE_PROJECT_ID})
        _db = firestore.client()
        _store = FirestoreStore(_db)
        _ready = True


def set_store_for_tests(store: Store, db=None) -> None:
    global _ready, _store, _db
    _store, _db, _ready = store, db, True


# ---------------------------------------------------------------- helpers
def client_key_for_ip(ip: str) -> str:
    salt = os.getenv("GUEST_HASH_SALT", "dw-guest")
    return "ip_" + hashlib.sha256(f"{salt}|{ip}".encode()).hexdigest()[:32]


def verify_token(authorization: Optional[str]) -> Optional[str]:
    """Return the Firebase uid, None if no token supplied. Raises GateError(401) if invalid."""
    if not authorization:
        return None
    parts = authorization.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise GateError(401, "auth_invalid", "Malformed Authorization header")
    _init_firebase()
    from firebase_admin import auth

    try:
        decoded = auth.verify_id_token(parts[1].strip())
    except Exception as e:  # expired / bad signature / wrong project
        logger.info("token rejected: %s", type(e).__name__)
        raise GateError(401, "auth_invalid", "Invalid or expired sign-in token")
    # Anonymous Firebase sessions (website journal) are free to mint: a new one per cleared
    # browser would give a fresh free quota. Meter them like guests (per IP) instead.
    if (decoded.get("firebase") or {}).get("sign_in_provider") == "anonymous":
        return None
    return decoded["uid"]


_premium_cache: dict[str, tuple[float, bool]] = {}


def _firestore_premium(uid: str) -> bool:
    user = _db.collection("users").document(uid).get()
    d = user.to_dict() if user.exists else {}
    if d.get("isPremium") is True or (d.get("premium") or {}).get("active") is True:
        return True
    bill = _db.collection("users").document(uid).collection("meta").document("billing").get()
    b = bill.to_dict() if bill.exists else {}
    return b.get("premium") is True or b.get("active") is True


def _revenuecat_premium(uid: str) -> bool:
    key = os.getenv("REVENUECAT_SECRET_KEY", "").strip()
    if not key:
        return False
    try:
        r = requests.get(
            f"https://api.revenuecat.com/v1/subscribers/{requests.utils.quote(uid, safe='')}",
            headers={"Authorization": f"Bearer {key}", "Accept": "application/json"},
            timeout=6,
        )
        if r.status_code != 200:
            logger.warning("revenuecat status %s", r.status_code)
            return False
        ent = (r.json().get("subscriber", {}).get("entitlements", {}) or {}).get(ENTITLEMENT_ID)
        if not ent:
            return False
        exp = ent.get("expires_date")
        if exp is None:
            return True  # lifetime
        from datetime import datetime, timezone

        return datetime.fromisoformat(exp.replace("Z", "+00:00")) > datetime.now(timezone.utc)
    except Exception as e:
        logger.warning("revenuecat check failed: %s", type(e).__name__)
        return False


def is_premium(uid: str, now: Optional[float] = None) -> bool:
    now = now or time.time()
    hit = _premium_cache.get(uid)
    if hit and now - hit[0] < PREMIUM_CACHE_SECONDS:
        return hit[1]
    premium = False
    try:
        premium = _firestore_premium(uid)
    except Exception as e:
        logger.warning("firestore premium read failed: %s", type(e).__name__)
    if not premium:
        premium = _revenuecat_premium(uid)
    if premium:  # only cache positives so a new purchase is seen immediately
        _premium_cache[uid] = (now, True)
    return premium


# ---------------------------------------------------------------- public API
def _teaser(key: str, now: float) -> Reservation:
    ok, n = _store.force_increment("t_" + key, TEASER_DAILY_CAP, now)
    if not ok:
        raise GateError(402, "limit_reached", "Free limit reached. Sign in or subscribe to Premium.")
    return Reservation("t_" + key, False, n, True, locked=True)


def reserve(
    authorization: Optional[str],
    client_ip: str,
    now: Optional[float] = None,
    want_teaser: bool = False,
) -> Reservation:
    """Raise GateError(401/402/429) or return a Reservation. Call before the OpenAI request.

    want_teaser=True (website, client counter exhausted): premium / credits still get the full
    answer; everyone else gets a locked teaser without spending a free use."""
    now = now or time.time()
    try:
        uid = verify_token(authorization)  # GateError(401) passes through
        if not _ready:
            _init_firebase()
        if uid is None:
            key = client_key_for_ip(client_ip)
            if want_teaser:
                return _teaser(key, now)
            ok, count = _store.reserve(key, GUEST_DAILY_LIMIT, now)
            if ok or not ENFORCE:
                return Reservation(key, False, count, ok)
            if TEASER_ON_LIMIT:
                return _teaser(key, now)
            raise GateError(402, "limit_reached", "Free limit reached. Sign in or subscribe to Premium.")

        count = 0
        if not want_teaser:
            ok, count = _store.reserve(uid, FREE_LIMIT, now)
            if ok:
                return Reservation(uid, False, count, True)
        if is_premium(uid, now):
            ok2, count2 = _store.force_increment(uid, PREMIUM_DAILY_CAP, now)
            if ok2:
                return Reservation(uid, True, count2, True)
            raise GateError(429, "daily_cap", "Daily request cap reached. Try again tomorrow.")
        if CREDITS_ENABLED:
            okc, left = _store.consume_credit(uid)
            if okc:
                logger.info("credit used uid=%s left=%s", uid[:6], left)
                return Reservation(uid, False, count, True, credit=True, credits_left=left)
        if want_teaser or (ENFORCE and TEASER_ON_LIMIT):
            return _teaser(uid, now)
        if not ENFORCE:
            logger.info("DRY-RUN: would block uid=%s", uid[:6])
            return Reservation(uid, False, count, False)
        raise GateError(402, "limit_reached", "Free limit reached. Subscribe to Premium to continue.")
    except GateError:
        raise
    except Exception as e:
        logger.error("usage gate failure: %s", e, exc_info=True)
        if FAIL_OPEN:
            return Reservation("", False, 0, False)
        raise GateError(503, "gate_unavailable", "Please try again in a moment.")


def refund(res: Reservation, now: Optional[float] = None) -> None:
    if not res.reserved or not res.key:
        return
    try:
        if res.credit:
            _store.refund_credit(res.key)
            return
        _store.refund(res.key, now or time.time())
    except Exception as e:
        logger.warning("refund failed: %s", type(e).__name__)
