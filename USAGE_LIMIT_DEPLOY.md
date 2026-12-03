# Server-side free limit for the mobile app bot (branch server-usage-limit — NOT deployed, NOT pushed)

New endpoint `POST /api/app/interpret` (server.py + usage_gate.py). The website keeps using the
unchanged `/api/interpret`. The mobile app (play-billing branch) is switched to the new endpoint.

## Behaviour
- `Authorization: Bearer <Firebase ID token>` -> verified with Firebase Admin (project dream-wisdom-d12c9) -> uid.
- Free: 1 request per rolling 24 h per uid (`FREE_BOT_LIMIT`), stored in the NEW Firestore collection `botUsage/{uid}`.
- Over the limit -> premium? `users/{uid}.isPremium` (or premium.active / meta/billing) OR RevenueCat
  entitlement `dream_wisdom_premium` (REST v1, app_user_id = Firebase uid; the app calls Purchases.logIn(uid)).
  Premium: unlimited up to 100/day (`PREMIUM_DAILY_CAP`). Otherwise HTTP 402 `{"code":"limit_reached"}`.
- No token (guest) -> counted per hashed client IP, 3/day (`GUEST_DAILY_LIMIT`). Bad/expired token -> 401 `auth_invalid`.
- Reservation is taken BEFORE the OpenAI call and refunded if it fails.
- Also moved the blocking `interpret()` into a threadpool for the new endpoint (the old one blocks the event loop).
- Existing per-IP slowapi limit (30/min) still applies.
- Fails OPEN on Firestore/Firebase errors (`USAGE_GATE_FAIL_OPEN=0` to fail closed). `USAGE_GATE_ENFORCE` defaults to 0 = dry run (log only); set it to 1 to enforce.

## Render environment variables (service noor-dreams-bot-nowl)
| Var | Value |
|---|---|
| FIREBASE_SERVICE_ACCOUNT_JSON | JSON of a service account of project dream-wisdom-d12c9 (see below) |
| REVENUECAT_SECRET_KEY | RevenueCat **secret** v1 key (sk_…) — project Settings → API keys. Never put in the app. |
| REVENUECAT_ENTITLEMENT_ID | dream_wisdom_premium (default) |
| GUEST_HASH_SALT | any random string |
Optional: FREE_BOT_LIMIT=1, GUEST_DAILY_LIMIT=3, PREMIUM_DAILY_CAP=100, USAGE_GATE_ENFORCE, USAGE_GATE_FAIL_OPEN.

Service account: create a NEW one (e.g. `bot-usage-gate`) in project dream-wisdom-d12c9 with role
"Cloud Datastore User" (Firestore read/write; IAM cannot restrict it to one collection — the code only reads
`users/*` and writes `botUsage/*`). Download its JSON key and paste into the Render env var; don't commit it.
No Firestore rules change is needed (Admin SDK bypasses rules; clients still can't read botUsage because rules deny by default —
check that your rules have no wildcard allow).

## Deploy steps (when you approve)
1. Review/merge branch `server-usage-limit` (git diff origin/main). Push it, open a PR or push to main.
   Render auto-deploys from GitHub (BaukaUtep/noor-dreams-bot, main) — confirm in the Render dashboard.
2. Add the env vars above BEFORE the deploy. First run with `USAGE_GATE_ENFORCE=0` (dry run), watch logs for
   "DRY-RUN: would block", then set it to 1.
3. requirements.txt gains `firebase-admin`. The first build takes longer.
4. Release the new app build (it calls /api/app/interpret). Old app versions keep using /api/interpret (still open!).
   After most users update, optionally set the old endpoint to require an Origin from the website
   (not implemented — the website calls it from the browser).

## Risks
- Website: not touched (separate endpoint, same CORS). Firebase: only reads users/*, writes botUsage/* (new).
- Residual gap: `/api/interpret` is still anonymous because the website uses it, so someone who calls it directly
  gets answers with only the 30/min/IP limit. Closing that needs a website change (e.g. require Firebase token or
  reCAPTCHA there) — separate decision.
- Guest limit is per IP (mobile carriers share IPs) — raise GUEST_DAILY_LIMIT if honest users get blocked.
- Misconfigured credentials => gate fails open (logged as "usage gate failure"). Check logs after deploy.
- Unit tests: `python test_usage_gate.py` (in-memory store; Firestore/RevenueCat calls are not exercised offline).
