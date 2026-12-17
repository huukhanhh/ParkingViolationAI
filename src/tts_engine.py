"""Vietnamese text-to-speech engine (gTTS vi-VN + edge-tts fallback) with local disk cache."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
TTS_CACHE_DIR = WORKSPACE_ROOT / "local_data" / "tts_cache"
BUNDLED_TTS_DIR = WORKSPACE_ROOT / "assets" / "tts"

DEFAULT_VI_VOICE = "vi-VN-gTTS"
EDGE_VI_VOICE = "vi-VN-HoaiMyNeural"

TEST_VOICE_TEXT = (
    "Âm thanh cảnh báo ParkingAI đã sẵn sàng. "
    "Phát hiện xe đỗ trong vùng cấm. Vui lòng di chuyển xe ngay."
)
GENERIC_ALERT_TEXT = "Phát hiện xe đỗ trong vùng cấm. Vui lòng di chuyển xe ngay."

_BUNDLED_MAP = {
    TEST_VOICE_TEXT: "test_voice.mp3",
    GENERIC_ALERT_TEXT: "generic_alert.mp3",
}


def _cache_path(text: str, voice: str = DEFAULT_VI_VOICE) -> Path:
    key = hashlib.sha256(f"{voice}|{text.strip()}".encode("utf-8")).hexdigest()[:20]
    return TTS_CACHE_DIR / f"vi_{key}.mp3"


def _gtts_to_bytes(text: str, timeout_s: float = 10.0) -> bytes:
    from gtts import gTTS

    buf = io.BytesIO()
    tts = gTTS(text=text, lang="vi", tld="com.vn", slow=False, timeout=timeout_s)
    tts.write_to_fp(buf)
    return buf.getvalue()


async def _edge_tts_to_bytes(text: str, voice: str = EDGE_VI_VOICE) -> bytes:
    import edge_tts

    comm = edge_tts.Communicate(text=text, voice=voice, rate="+0%")
    chunks: list[bytes] = []
    async for msg in comm.stream():
        if msg.get("type") == "audio":
            data = msg.get("data")
            if data:
                chunks.append(data)
    return b"".join(chunks)


def _synthesize_online(text: str, timeout_s: float = 10.0) -> bytes | None:
    """Synthesize genuine Vietnamese MP3 using gTTS (primary) or edge-tts (secondary)."""
    try:
        mp3 = _gtts_to_bytes(text, timeout_s=timeout_s)
        if mp3 and len(mp3) > 128:
            return mp3
    except Exception:
        pass

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            mp3 = pool.submit(lambda: asyncio.run(_edge_tts_to_bytes(text))).result(timeout=timeout_s)
        if mp3 and len(mp3) > 128:
            return mp3
    except Exception:
        pass

    return None


def get_vietnamese_mp3_bytes(
    text: str,
    *,
    allow_network: bool = True,
) -> bytes | None:
    """Return MP3 bytes for Vietnamese text from local cache, bundled offline assets, or live TTS."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return None

    # 1. Local disk cache (0ms)
    cpath = _cache_path(cleaned)
    if cpath.is_file() and cpath.stat().st_size > 128:
        return cpath.read_bytes()

    # 2. Pre-bundled offline Vietnamese MP3 assets (0ms, works 100% offline!)
    bundled_name = _BUNDLED_MAP.get(cleaned)
    if bundled_name:
        bpath = BUNDLED_TTS_DIR / bundled_name
        if bpath.is_file() and bpath.stat().st_size > 128:
            return bpath.read_bytes()

    # 3. Online synthesis (gTTS vi-VN -> edge-tts fallback) and cache to disk
    if allow_network:
        mp3_bytes = _synthesize_online(cleaned, timeout_s=10.0)
        if mp3_bytes and len(mp3_bytes) > 128:
            TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cpath.write_bytes(mp3_bytes)
            return mp3_bytes

    # 4. Offline safety fallback: never fall back to English voice, play bundled Vietnamese generic alert
    fallback_generic = BUNDLED_TTS_DIR / "generic_alert.mp3"
    if fallback_generic.is_file() and fallback_generic.stat().st_size > 128:
        return fallback_generic.read_bytes()

    return None


def synthesize_vietnamese_audio_data_url(
    text: str,
    *,
    allow_network: bool = True,
) -> str | None:
    """Return a base64 `data:audio/mpeg;base64,...` URI for genuine Vietnamese speech."""
    mp3 = get_vietnamese_mp3_bytes(text, allow_network=allow_network)
    if not mp3:
        return None
    b64 = base64.b64encode(mp3).decode("ascii")
    return f"data:audio/mpeg;base64,{b64}"


def prewarm_bundled_vietnamese_audio() -> dict[str, Path]:
    """Generate and persist bundled offline Vietnamese MP3 clips into assets/tts/."""
    BUNDLED_TTS_DIR.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Path] = {}
    for text, filename in _BUNDLED_MAP.items():
        dest = BUNDLED_TTS_DIR / filename
        mp3 = _synthesize_online(text, timeout_s=15.0)
        if not mp3 or len(mp3) <= 128:
            raise RuntimeError(f"Không tạo được âm thanh tiếng Việt cho: {filename}")
        dest.write_bytes(mp3)
        generated[filename] = dest
    return generated
