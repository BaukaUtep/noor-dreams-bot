# bot.py (IMPROVED VERSION - Telegram Bot, Text Only)
import os
import time
import requests
import re
import signal
import sys
import logging
import hashlib
from typing import List
from collections import defaultdict

from openai import OpenAI
from pinecone import Pinecone

# ===== CONFIGURATION =====
TELEGRAM_TOKEN   = os.getenv("TELEGRAM_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN")
OPENAI_API_KEY   = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX   = os.getenv("PINECONE_INDEX_NAME") or "noor-dreams"
# Retrieval calibration for index "noor-dreams" (cosine, text-embedding-3-small, 55.8k sentences).
# Measured 2026-12-03 on 18 classic-symbol queries (ru/kk/en): all top-20 scores were 0.38-0.72,
# so an absolute floor of 0.25 never filtered anything. On-topic English hits score 0.60-0.69;
# ru/kk same-language hits are often off-topic (ru 0.42-0.62, kk 0.59-0.72 even when wrong).
# So: absolute floor + a relative band below the best score, and always keep the best few.
PINECONE_MIN_SCORE = float(os.getenv("PINECONE_MIN_SCORE", "0.35"))
PINECONE_REL_BAND = float(os.getenv("PINECONE_REL_BAND", "0.08"))  # keep score >= best - band
PINECONE_KEEP_TOP = int(os.getenv("PINECONE_KEEP_TOP", "3"))        # always keep the best N

# Model settings (TEXT ONLY)
EMBED_MODEL      = "text-embedding-3-small"
EMBED_DIM        = 1536
CHAT_MODEL       = os.getenv("CHAT_MODEL", "gpt-6-luna")  # TEXT ONLY - no images, no voice
TOP_K            = 5

# API endpoints
TELEGRAM_API     = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}"

# Limits and timeouts
MAX_MESSAGE_LENGTH    = 500
MIN_MESSAGE_LENGTH    = 3
MAX_TOKENS_OUTPUT     = 800
OPENAI_TIMEOUT        = 30.0
TELEGRAM_TIMEOUT      = 30
REQUEST_TIMEOUT       = 10

# Rate limiting (Telegram gets LESS traffic than web)
# More lenient since web is the primary channel
MIN_REQUEST_INTERVAL  = 2  # seconds between requests per user (was 3)

# Telegram limits
TELEGRAM_MAX_MESSAGE_LENGTH = 4096

# File for persisting offset
OFFSET_FILE = "bot_offset.txt"

# Retrieval settings
MIN_CONTEXTS     = 2
PER_SYMBOL_MAX   = 3
UNFILTERED_TOP_K = 20
TRANSLATE_FALLBACK = True

# Fallback messages
FALLBACK = {
    "English": "This interpretation is not present in the provided excerpts.",
    "Russian": "Этого толкования нет в предоставленных отрывках.",
    "Kazakh":  "Түсіндіру берілген үзінділерде жоқ."
}

# Allowed mild generalizations
GENERALIZATION_HINTS = """
Allowed mild generalizations (label them):
phone/mobile -> communication/message (generalized)
talking/speaking/chatting -> communication/speech (generalized)
car/driving/vehicle -> journey/travel (generalized)
computer/laptop -> record/knowledge (generalized)
"""

# ===== LOGGING SETUP =====
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('bot.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class _RedactFilter(logging.Filter):
    """Never let the Telegram token (it is part of every Telegram URL) reach the logs."""

    def filter(self, record):
        try:
            msg = record.getMessage()
            tokens = [t for t in (TELEGRAM_TOKEN,) if t]
            changed = False
            for t in tokens:
                if t in msg:
                    msg = msg.replace(t, "<redacted>")
                    changed = True
            msg2 = re.sub(r"bot\d{6,}:[A-Za-z0-9_-]{20,}", "bot<redacted>", msg)
            if msg2 != msg or changed:
                record.msg, record.args = msg2, None
        except Exception:
            pass
        return True


for _h in logging.getLogger().handlers:
    _h.addFilter(_RedactFilter())


def _safe_err(e: Exception) -> str:
    """Exception text with any Telegram token/URL removed."""
    txt = f"{type(e).__name__}: {e}"
    if TELEGRAM_TOKEN:
        txt = txt.replace(TELEGRAM_TOKEN, "<redacted>")
    return re.sub(r"https://api\.telegram\.org/\S+", "https://api.telegram.org/<redacted>", txt)


def _chat_tag(chat_id) -> str:
    """Pseudonymous chat id for logs."""
    return hashlib.sha256(f"tg|{chat_id}".encode()).hexdigest()[:8]

# ===== VALIDATE ENVIRONMENT =====
if not OPENAI_API_KEY:
    raise RuntimeError("No OPENAI_API_KEY set")
if not PINECONE_API_KEY:
    raise RuntimeError("No PINECONE_API_KEY set")

# ===== INIT CLIENTS =====
try:
    openai_client = OpenAI(api_key=OPENAI_API_KEY)
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(PINECONE_INDEX)
    logger.info("API clients initialized successfully")
    logger.info(f"Using model: {CHAT_MODEL} (text-only)")
except Exception as e:
    logger.error(f"Failed to initialize API clients: {e}")
    raise

# ===== RATE LIMITING =====
user_last_request = defaultdict(float)  # chat_id -> timestamp

def check_rate_limit(chat_id: int) -> tuple[bool, float]:
    """
    Returns (can_proceed, seconds_remaining)
    """
    now = time.time()
    last_request = user_last_request[chat_id]
    time_since_last = now - last_request

    if time_since_last < MIN_REQUEST_INTERVAL:
        remaining = MIN_REQUEST_INTERVAL - time_since_last
        return False, remaining

    user_last_request[chat_id] = now
    return True, 0.0

# ===== OFFSET PERSISTENCE =====
def save_offset(offset: int):
    """Save the last processed update offset to file"""
    try:
        with open(OFFSET_FILE, 'w') as f:
            f.write(str(offset))
    except Exception as e:
        logger.error(f"Failed to save offset: {e}")

def load_offset() -> int:
    """Load the last processed update offset from file"""
    if os.path.exists(OFFSET_FILE):
        try:
            with open(OFFSET_FILE, 'r') as f:
                return int(f.read().strip())
        except Exception as e:
            logger.error(f"Failed to load offset: {e}")
    return None

# ===== TELEGRAM HELPERS =====
def get_updates(offset=None, timeout=TELEGRAM_TIMEOUT):
    """Get updates from Telegram with improved error handling"""
    try:
        r = requests.get(
            f"{TELEGRAM_API}/getUpdates",
            params={"offset": offset, "timeout": timeout},
            timeout=timeout + 5,
        )
        r.raise_for_status()
        return r.json().get("result", [])
    except requests.exceptions.Timeout:
        logger.debug("get_updates timeout (normal for long polling)")
        return []
    except requests.exceptions.RequestException as e:
        logger.error(f"get_updates request error: {_safe_err(e)}")
        return []
    except Exception as e:
        logger.error(f"get_updates unexpected error: {_safe_err(e)}")
        return []

def send_message(chat_id: int, text: str):
    """
    Send message to Telegram, handling the 4096 character limit
    TEXT ONLY - no images, voice, or other media
    """
    if not text:
        logger.warning(f"Attempted to send empty message to {_chat_tag(chat_id)}")
        return

    try:
        # If message fits in one telegram message
        if len(text) <= TELEGRAM_MAX_MESSAGE_LENGTH:
            requests.post(
                f"{TELEGRAM_API}/sendMessage",
                json={"chat_id": chat_id, "text": text},
                timeout=REQUEST_TIMEOUT,
            )
        else:
            # Split into chunks if response is very long
            chunks = []
            current_chunk = ""

            for line in text.split('\n'):
                if len(current_chunk) + len(line) + 1 <= TELEGRAM_MAX_MESSAGE_LENGTH:
                    current_chunk += line + '\n'
                else:
                    if current_chunk:
                        chunks.append(current_chunk)
                    current_chunk = line + '\n'

            if current_chunk:
                chunks.append(current_chunk)

            # Send chunks
            for i, chunk in enumerate(chunks):
                requests.post(
                    f"{TELEGRAM_API}/sendMessage",
                    json={
                        "chat_id": chat_id,
                        "text": chunk if i == 0 else f"(continued...)\n\n{chunk}"
                    },
                    timeout=REQUEST_TIMEOUT,
                )
                if i < len(chunks) - 1:
                    time.sleep(0.5)  # Avoid rate limits

            logger.info(f"Sent long message to {_chat_tag(chat_id)} in {len(chunks)} parts")

    except Exception as e:
        logger.error(f"send_message error for chat {_chat_tag(chat_id)}: {_safe_err(e)}")

# ===== LANGUAGE DETECTION =====
def detect_language(text: str) -> str:
    """Detect language from text (Kazakh, Russian, or English) - IMPROVED"""
    t = text.lower()

    # Kazakh distinctive letters (expanded with uppercase variants)
    if re.search(r"[ңғүұқәіөһӘәІіҢңҒғҮүҰұҚқӨөҺһ]", t):
        return "kk"

    # Common Kazakh words that don't contain distinctive letters
    # This helps detect words like "арыстан" (lion)
    kazakh_indicators = [
        "арыстан", "түс", "түсінде", "көру", "көрсе", "болу", "білдіреді",
        "мүмкін", "пайғамбар", "жүру", "келу", "бару", "қарау", "деген",
        "екен", "еді", "емес", "тұра"
    ]
    for indicator in kazakh_indicators:
        if indicator in t:
            return "kk"

    # Cyrillic (assume Russian if not Kazakh)
    if re.search(r"[А-Яа-яЁё]", text):
        return "ru"

    return "en"

LANG_NAME = {
    "en": "English",
    "ru": "Russian",
    "kk": "Kazakh"
}

# ===== EMBEDDINGS =====
def embed_texts(texts: List[str]) -> List[List[float]]:
    """Generate embeddings for texts using OpenAI"""
    try:
        resp = openai_client.embeddings.create(
            model=EMBED_MODEL,
            input=texts,
            dimensions=EMBED_DIM,
            timeout=OPENAI_TIMEOUT
        )
        return [d.embedding for d in resp.data]
    except Exception as e:
        logger.error(f"Embedding error: {e}")
        raise

# ===== RETRIEVAL =====
def _build_grouped_contexts(matches):
    """
    Group sentences by symbol_id and keep up to PER_SYMBOL_MAX per symbol
    """
    buckets = {}
    scores = [s for s in ((m.get("score") if isinstance(m, dict) else getattr(m, "score", None))
                          for m in (matches or [])) if s is not None]
    best = max(scores) if scores else None
    for rank, m in enumerate(matches or []):
        md = m.get("metadata", {}) if isinstance(m, dict) else (getattr(m, "metadata", {}) or {})

        symbol_id    = (md.get("symbol_id") or "symbol").strip()
        symbol_label = (md.get("symbol_label") or symbol_id).strip()
        sent_idx     = md.get("sentence_index", "?")
        sent_text    = (md.get("text") or md.get("sentence_text") or md.get("content") or "").strip()
        lang         = md.get("lang")

        score = m.get("score") if isinstance(m, dict) else getattr(m, "score", None)
        if score is not None and rank >= PINECONE_KEEP_TOP:
            if score < PINECONE_MIN_SCORE:
                continue
            if best is not None and score < best - PINECONE_REL_BAND:
                continue

        if not sent_text:
            continue

        b = buckets.setdefault(symbol_id, {"label": symbol_label, "items": []})
        if len(b["items"]) < PER_SYMBOL_MAX:
            b["items"].append((sent_idx, sent_text, lang))

    # Convert to prompt-ready blocks
    contexts = []
    for sid, data in buckets.items():
        label = data["label"]
        lines = [f"[{label} · {sid}]"]
        for (idx, text, lg) in data["items"]:
            lg_tag = f" ({lg})" if lg else ""
            lines.append(f"• (sent {idx}){lg_tag} {text}")
        contexts.append("\n".join(lines))

    return contexts

def _query_with_filter(emb, filter_obj, top_k):
    """Query Pinecone with optional filter"""
    res = index.query(vector=emb, top_k=top_k, include_metadata=True, filter=filter_obj)
    return res.get("matches") if isinstance(res, dict) else getattr(res, "matches", [])

def _translate_to_english(text: str) -> str:
    """Translate text to English using OpenAI"""
    try:
        chat = openai_client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": "Translate to English. Keep names and religious terms intact."},
                {"role": "user",   "content": text}
            ],
            max_completion_tokens=800,
            reasoning_effort="none",
            timeout=OPENAI_TIMEOUT
        )
        return chat.choices[0].message.content.strip()
    except Exception as e:
        logger.error(f"Translation error: {e}")
        raise

def retrieve_context(question: str, lang_code: str, top_k=TOP_K):
    """
    Retrieve relevant context from Pinecone.

    English: same-language search only (embeddings are strong in English).
    Russian/Kazakh: the English part of the index is much more reliable (e.g. "змея в прозрачной
    воде" -> ru hits River/Mirage/Sword at 0.42-0.44, but the English query -> Snake at 0.62-0.68),
    so we ALWAYS translate to English and search the English sentences first, then add the best
    same-language sentences. Previously the English pass only ran when the same-language pass
    found < 2 symbols, which practically never happened, so off-topic ru/kk excerpts were used.
    """
    emb = embed_texts([question])[0]

    if lang_code == "en":
        try:
            contexts = _build_grouped_contexts(_query_with_filter(emb, {"lang": "en"}, UNFILTERED_TOP_K))
            if contexts:
                logger.info(f"Found {len(contexts)} contexts (en)")
                return contexts[:6]
        except Exception as e:
            logger.error(f"Pinecone query error (en): {_safe_err(e)}")

    contexts: List[str] = []
    # Pass 1: translate to English and search the English sentences (primary for ru/kk)
    if lang_code != "en" and TRANSLATE_FALLBACK:
        try:
            eng_q = _translate_to_english(question)
            emb_en = embed_texts([eng_q])[0]
            contexts += _build_grouped_contexts(_query_with_filter(emb_en, {"lang": "en"}, UNFILTERED_TOP_K))[:4]
        except Exception as e:
            logger.error(f"Pinecone query error (translate->en): {_safe_err(e)}")

    # Pass 2: same-language sentences (adds native wording; secondary)
    try:
        same = _build_grouped_contexts(_query_with_filter(emb, {"lang": lang_code}, top_k))
        contexts += same[:2]
    except Exception as e:
        logger.error(f"Pinecone query error (same-language): {_safe_err(e)}")

    # Pass 3: unfiltered, only if nothing so far
    if not contexts:
        try:
            contexts = _build_grouped_contexts(_query_with_filter(emb, None, UNFILTERED_TOP_K))[:6]
        except Exception as e:
            logger.error(f"Pinecone query error (unfiltered): {_safe_err(e)}")

    if contexts:
        logger.info(f"Found {len(contexts)} contexts ({lang_code})")
    else:
        logger.warning("No contexts found for question")
    return contexts

# ===== PROMPT BUILDING =====
def build_system_prompt(lang: str, contexts: List[str]) -> str:
    """Build system prompt with retrieved contexts"""
    lang_name = LANG_NAME.get(lang, "English")
    fb = FALLBACK.get(lang_name, FALLBACK["English"])
    joined = "\n---\n".join(contexts) if contexts else "[NO RELEVANT EXCERPTS]"

    return f"""
You are an Islamic dream interpreter analyzing visions through classical Islamic sources (Ibn Sirin and the classical tradition). Follow these guidelines:

RULES:
1) RESPOND IN USER'S LANGUAGE: Always match the language of the dream question. Excerpts may be in English; translate their meaning naturally.
2) EXCERPTS FIRST: Base the interpretation on the excerpts below whenever they cover the dream's symbols. Ignore excerpts that are clearly about other symbols.
3) WEAK OR MISSING EXCERPTS: If the excerpts do not cover a main symbol, still help: give a brief, cautious meaning from the well-known general Islamic dream tradition, worded as "in the classical tradition this is often understood as…". Never say the excerpts lack the interpretation and never refuse because of that.
4) NO FABRICATED SOURCES: Do not quote or cite specific hadith, Quran verses, book titles or page numbers, and do not attribute exact quotes to scholars, unless that exact text is in the excerpts.
5) MODERN ITEMS: Map to classical symbols as needed, and label such mappings as (generalized).
6) Only if the message is not a dream or is unintelligible, reply: "{fb}"

GENERALIZATION HINTS:
{GENERALIZATION_HINTS.strip()}

EXCERPTS:
{joined}

RESPONSE FORMAT:
[Interpretation in 2–3 clear sentences]

[Optional: Additional symbolic meanings if relevant]

EXAMPLE FOR "БУТЫЛКА ВО СНЕ":
Приснившаяся бутылка может символизировать скрытые эмоции или желания, которые ждут своего выражения. Также может указывать на необходимость расслабления.

Символическое значение:
• Бутылка — скрытые чувства или невыраженные желания

EXAMPLE FOR "DREAM OF PHONE":
Dreaming of a phone may represent important messages or communications coming your way.

Symbolic meaning:
• Phone — important news (interpreted from classical message symbolism)

PROHIBITED:
- Technical details (sources, confidence levels)
- Empty sections like "Uninterpreted Elements: None"
- Mixing languages in response
- Saying that the excerpts/sources do not contain the interpretation
- Invented hadith, verse numbers or scholar quotes
""".strip()

def build_user_prompt(question: str, lang: str) -> str:
    """Build user prompt with question"""
    lang_name = LANG_NAME.get(lang, "English")
    return f"Interpret this dream in {lang_name}, grounded in the excerpts above: {question}"

# ===== CALL OPENAI CHAT =====
def interpret(question: str) -> str:
    """
    Main interpretation function - used by both bot and web API
    TEXT ONLY - gpt-6-luna (no images, no voice)
    """
    # Validate input
    question = question.strip()
    if len(question) < MIN_MESSAGE_LENGTH:
        raise ValueError(f"Dream too short (minimum {MIN_MESSAGE_LENGTH} characters)")
    if len(question) > MAX_MESSAGE_LENGTH:
        raise ValueError(f"Dream too long (maximum {MAX_MESSAGE_LENGTH} characters)")

    lang = detect_language(question)
    logger.info(f"Question length={len(question)} | Detected language: {LANG_NAME.get(lang, 'unknown')} ({lang})")

    contexts = retrieve_context(question, lang)
    logger.info(f"Retrieved {len(contexts)} context blocks")
    system_prompt = build_system_prompt(lang, contexts)
    user_prompt = build_user_prompt(question, lang)

    try:
        chat = openai_client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt}
            ],
            max_completion_tokens=MAX_TOKENS_OUTPUT,
            reasoning_effort="none",
            temperature=0.3,
            timeout=OPENAI_TIMEOUT
        )
        answer = chat.choices[0].message.content.strip()
        logger.info("Successfully generated interpretation")
        return answer

    except Exception as e:
        logger.error(f"OpenAI API error: {e}")
        raise

# ===== TEASER (website funnel: over-limit users see only the verdict) =====
TEASER_MAX_TOKENS = int(os.getenv("TEASER_MAX_TOKENS", "160"))


def interpret_teaser(question: str) -> dict:
    """Short verdict for a locked answer: {"tone": "good"|"warning"|"mixed", "verdict": str}.
    Uses the same retrieval as interpret() so the verdict matches the full answer, but asks
    for 1-2 sentences only (cheaper). The full interpretation is NOT generated or returned."""
    import json as _json

    question = question.strip()
    if len(question) < MIN_MESSAGE_LENGTH or len(question) > MAX_MESSAGE_LENGTH:
        raise ValueError("Invalid dream length")
    lang = detect_language(question)
    lang_name = LANG_NAME.get(lang, "English")
    contexts = retrieve_context(question, lang)
    system_prompt = build_system_prompt(lang, contexts) + f"""

TEASER MODE (overrides RESPONSE FORMAT):
Return ONLY a JSON object: {{"tone": "good" | "warning" | "mixed", "verdict": "..."}}
- tone: overall sign of the dream in the classical tradition (good = glad tidings, warning = caution/test, mixed).
- verdict: 1-2 short sentences in {lang_name}: the overall sign and its main theme, without the detailed
  symbol-by-symbol meaning and without advice (the user unlocks those separately). No sources.
"""
    chat = openai_client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Dream ({lang_name}): {question}"},
        ],
        max_completion_tokens=TEASER_MAX_TOKENS,
        reasoning_effort="none",
        temperature=0.2,
        timeout=OPENAI_TIMEOUT,
    )
    raw = (chat.choices[0].message.content or "").strip()
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        data = _json.loads(m.group(0) if m else raw)
    except Exception:
        data = {"tone": "mixed", "verdict": raw.split("\n")[0][:300]}
    tone = data.get("tone") if data.get("tone") in ("good", "warning", "mixed") else "mixed"
    verdict = str(data.get("verdict") or "").strip()[:400]
    if not verdict:
        raise RuntimeError("empty teaser")
    return {"tone": tone, "verdict": verdict}

# ===== MAIN BOT LOOP =====
def signal_handler(sig, frame):
    """Handle graceful shutdown"""
    logger.info("Received shutdown signal, stopping bot...")
    sys.exit(0)

def main():
    """
    Main bot loop with improved error handling and rate limiting
    TEXT ONLY - handles only text messages (no images, voice, documents)
    """
    if not TELEGRAM_TOKEN:
        raise RuntimeError("No TELEGRAM_TOKEN set")

    logger.info("=" * 60)
    logger.info("Dream Bot Started (Telegram)")
    logger.info("=" * 60)
    logger.info(f"Model: {CHAT_MODEL} (text-only)")
    logger.info(f"Rate limit: {MIN_REQUEST_INTERVAL}s per user")
    logger.info(f"Message length: {MIN_MESSAGE_LENGTH}-{MAX_MESSAGE_LENGTH} chars")
    logger.info(f"Note: Web API is primary channel, Telegram is secondary")
    logger.info("=" * 60)

    signal.signal(signal.SIGINT, signal_handler)

    offset = load_offset()
    if offset:
        logger.info(f"Resuming from offset {offset}")

    while True:
        try:
            updates = get_updates(offset)

            for upd in updates:
                offset = upd["update_id"] + 1

                msg = upd.get("message", {})
                chat_id = msg.get("chat", {}).get("id")
                text = msg.get("text", "")

                # Ignore non-text messages (photos, voice, documents, etc.)
                if msg.get("photo") or msg.get("voice") or msg.get("document") or msg.get("video"):
                    if chat_id:
                        send_message(
                            chat_id,
                            "⚠️ I can only interpret text descriptions of dreams.\n\n"
                            "Please describe your dream in words (English, Russian, or Kazakh)."
                        )
                    continue

                if not chat_id or not text:
                    continue

                logger.info(f"Message from {_chat_tag(chat_id)} length={len(text)}")

                # Handle /start command
                if text.startswith("/start"):
                    send_message(
                        chat_id,
                        "👋 Welcome to DreamWisdom Bot!\n\n"
                        "I interpret dreams using classical Islamic sources.\n\n"
                        "🌐 Languages: English, Russian, Kazakh\n"
                        f"📝 Length: {MIN_MESSAGE_LENGTH}-{MAX_MESSAGE_LENGTH} characters\n"
                        "💬 Text only (no images or voice)\n\n"
                        "Just send me your dream description and I'll interpret it!"
                    )
                    continue

                # Check rate limit
                can_proceed, remaining = check_rate_limit(chat_id)
                if not can_proceed:
                    send_message(
                        chat_id,
                        f"⏳ Please wait {int(remaining)+1} seconds before sending another dream."
                    )
                    logger.warning(f"Rate limit: chat {_chat_tag(chat_id)}, {remaining:.1f}s remaining")
                    continue

                # Validate message length
                if len(text) > MAX_MESSAGE_LENGTH:
                    send_message(
                        chat_id,
                        f"❌ Dream too long ({len(text)} characters).\n\n"
                        f"Please keep it under {MAX_MESSAGE_LENGTH} characters."
                    )
                    logger.warning(f"Message too long from {_chat_tag(chat_id)}: {len(text)} chars")
                    continue

                if len(text.strip()) < MIN_MESSAGE_LENGTH:
                    send_message(
                        chat_id,
                        f"❌ Dream too short.\n\n"
                        f"Please provide at least {MIN_MESSAGE_LENGTH} characters."
                    )
                    continue

                # Process the dream
                send_message(chat_id, "⏳ Interpreting your dream...")

                try:
                    answer = interpret(text)
                    send_message(chat_id, answer)
                    logger.info(f"Success: chat {_chat_tag(chat_id)}")

                except ValueError as e:
                    # Client error (validation)
                    send_message(chat_id, f"❌ {str(e)}")
                    logger.warning(f"Validation error for {_chat_tag(chat_id)}: {e}")

                except Exception as e:
                    # Server error
                    send_message(
                        chat_id,
                        "❌ Sorry, I encountered an error while interpreting your dream.\n\n"
                        "Please try again in a moment."
                    )
                    logger.error(f"Error for chat {_chat_tag(chat_id)}: {_safe_err(e)}")

            # Save offset after processing all updates
            if offset:
                save_offset(offset)

            time.sleep(1)

        except KeyboardInterrupt:
            logger.info("Shutting down gracefully...")
            break

        except Exception as e:
            logger.error(f"Main loop error: {_safe_err(e)}")
            time.sleep(5)  # Wait before retrying

if __name__ == "__main__":
    main()
