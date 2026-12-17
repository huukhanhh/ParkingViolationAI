"""Browser Vietnamese audio alert controller using neural Vietnamese MP3 (vi-VN-HoaiMyNeural).

Guarantees genuine Vietnamese pronunciation on Windows even when the OS lacks a Vietnamese
SAPI5/Web Speech voice pack, while preserving:
- User-gesture 'Bật và thử âm thanh' unlock & speaker test.
- Strictly max 1 automatic playback per (run_id, event_id), resilient to Streamlit reruns.
- Immediate cancellation of queued or playing audio when event_id enters `closed`.
- Direct manual replay button per event.
"""
from __future__ import annotations

import json
from typing import Any

import streamlit.components.v1 as components

from src.tts_engine import (
    TEST_VOICE_TEXT,
    synthesize_vietnamese_audio_data_url,
)

_MANAGER_BOOTSTRAP_JS = """
function getParkingAudioManager() {
  let host = window;
  try {
    if (window.parent && window.parent.Audio !== undefined) {
      host = window.parent;
    }
  } catch (e) {
    host = window;
  }

  if (!host.__parkingaiAudioV2) {
    const AudioCtor = host.Audio || window.Audio;
    const synth = host.speechSynthesis || window.speechSynthesis || null;
    const mgr = {
      AudioCtor: AudioCtor,
      synth: synth,
      enabled: false,
      currentRunId: null,
      spokenByRun: {},
      cancelledByRun: {},
      queue: [],
      current: null,
      lastStatus: "Chưa bật âm thanh",
      getStrictVietnameseVoice() {
        if (!this.synth) return null;
        const voices = this.synth.getVoices() || [];
        return (
          voices.find((v) => v.lang && v.lang.toLowerCase() === "vi-vn") ||
          voices.find((v) => v.lang && v.lang.toLowerCase().startsWith("vi")) ||
          null
        );
      },
      stopCurrent() {
        if (this.current) {
          if (this.current.audio) {
            try {
              this.current.audio.onended = null;
              this.current.audio.onerror = null;
              this.current.audio.pause();
              this.current.audio.currentTime = 0;
            } catch (e) {}
          }
          this.current = null;
        }
        if (this.synth) {
          try { this.synth.cancel(); } catch (e) {}
        }
      },
      ensureRun(runId) {
        if (!runId) return;
        if (this.currentRunId !== runId) {
          this.resetRun(runId);
        }
      },
      resetRun(runId) {
        this.currentRunId = runId;
        this.queue = [];
        this.stopCurrent();
        if (runId) {
          this.spokenByRun[runId] = new Set();
          this.cancelledByRun[runId] = new Set();
        }
      },
      pump() {
        if (!this.enabled || this.current || this.queue.length === 0) return;
        const item = this.queue.shift();
        if (!item) return;
        const cancelled = this.cancelledByRun[item.runId];
        if (cancelled && cancelled.has(item.eventId)) {
          this.pump();
          return;
        }

        // Primary path: genuine Vietnamese neural MP3 audio
        if (item.audioUrl && this.AudioCtor) {
          const audio = new this.AudioCtor(item.audioUrl);
          this.current = { runId: item.runId, eventId: item.eventId, audio: audio };
          audio.onended = () => {
            if (this.current && this.current.audio === audio) {
              this.current = null;
            }
            this.pump();
          };
          audio.onerror = () => {
            this.lastStatus = "Không thể phát tệp âm thanh tự động (hãy bấm Đọc lại).";
            if (this.current && this.current.audio === audio) {
              this.current = null;
            }
            this.pump();
          };
          const playPromise = audio.play();
          if (playPromise && typeof playPromise.then === "function") {
            playPromise.then(() => {
              this.lastStatus = "Đang phát cảnh báo bằng giọng tiếng Việt (vi-VN)";
            }).catch(() => {
              this.lastStatus = "Trình duyệt chặn phát tự động — hãy bấm 'Bật và thử âm thanh' hoặc nút 'Đọc lại'.";
              if (this.current && this.current.audio === audio) {
                this.current = null;
              }
              this.pump();
            });
          }
          return;
        }

        // Secondary fallback ONLY if OS actually has a genuine Vietnamese Web Speech voice (never English!)
        const viVoice = this.getStrictVietnameseVoice();
        if (this.synth && viVoice && item.text) {
          const utt = new (host.SpeechSynthesisUtterance || SpeechSynthesisUtterance)(item.text);
          utt.lang = "vi-VN";
          utt.voice = viVoice;
          utt.rate = 0.92;
          this.current = { runId: item.runId, eventId: item.eventId, utt: utt };
          utt.onend = () => {
            if (this.current && this.current.utt === utt) this.current = null;
            this.pump();
          };
          utt.onerror = () => {
            if (this.current && this.current.utt === utt) this.current = null;
            this.pump();
          };
          try {
            this.synth.speak(utt);
            this.lastStatus = `Đang phát giọng Việt (${viVoice.name})`;
          } catch (e) {
            this.current = null;
          }
        } else {
          this.lastStatus = "Chưa tạo được âm thanh tiếng Việt (cảnh báo trực quan vẫn hiển thị).";
          this.pump();
        }
      },
      enqueue(runId, eventId, text, audioUrl) {
        if (!text && !audioUrl) return;
        this.ensureRun(runId);
        const spoken = this.spokenByRun[runId] || (this.spokenByRun[runId] = new Set());
        const cancelled = this.cancelledByRun[runId] || (this.cancelledByRun[runId] = new Set());
        if (spoken.has(eventId) || cancelled.has(eventId)) {
          return; // Strictly max once per event_id per video run
        }
        spoken.add(eventId);
        if (!this.enabled) {
          this.lastStatus = "Chưa bật âm thanh — hãy bấm 'Bật và thử âm thanh' trước khi chạy.";
          return;
        }
        this.queue.push({ runId: runId, eventId: eventId, text: text, audioUrl: audioUrl || null });
        this.pump();
      },
      cancelEvents(runId, eventIds) {
        if (!Array.isArray(eventIds) || eventIds.length === 0) return;
        this.ensureRun(runId);
        const cancelled = this.cancelledByRun[runId] || (this.cancelledByRun[runId] = new Set());
        const idSet = new Set(eventIds.map((x) => Number(x)));
        idSet.forEach((id) => cancelled.add(id));

        this.queue = this.queue.filter(
          (item) => !(item.runId === runId && idSet.has(Number(item.eventId)))
        );

        if (this.current && this.current.runId === runId && idSet.has(Number(this.current.eventId))) {
          this.stopCurrent();
          this.pump();
        }
      },
      speakManual(text, audioUrl) {
        this.enabled = true;
        this.stopCurrent();
        if (audioUrl && this.AudioCtor) {
          const audio = new this.AudioCtor(audioUrl);
          this.current = { runId: "__manual__", eventId: -1, audio: audio };
          audio.onended = () => {
            if (this.current && this.current.audio === audio) this.current = null;
          };
          audio.onerror = () => {
            if (this.current && this.current.audio === audio) this.current = null;
          };
          const p = audio.play();
          if (p && typeof p.catch === "function") {
            p.catch(() => {});
          }
          return {
            ok: true,
            msg: "Đã bật loa · Giọng đọc tiếng Việt (vi-VN)",
          };
        }
        const viVoice = this.getStrictVietnameseVoice();
        if (this.synth && viVoice && text) {
          const utt = new (host.SpeechSynthesisUtterance || SpeechSynthesisUtterance)(text);
          utt.lang = "vi-VN";
          utt.voice = viVoice;
          utt.rate = 0.92;
          this.synth.speak(utt);
          return { ok: true, msg: `Đã bật loa · Giọng Việt hệ thống: ${viVoice.name}` };
        }
        return {
          ok: false,
          msg: "Không có tệp âm thanh tiếng Việt và máy chưa cài gói giọng vi-VN.",
        };
      }
    };
    host.__parkingaiAudioV2 = mgr;
  }
  return host.__parkingaiAudioV2;
}
"""


def render_audio_enable_control(run_id: str) -> None:
    """Render the interactive 'Bật và thử âm thanh' control using genuine Vietnamese MP3 audio."""
    sample_audio_url = synthesize_vietnamese_audio_data_url(TEST_VOICE_TEXT)
    html = f"""
    <!doctype html>
    <html lang="vi"><head><meta charset="utf-8" />
    <style>
      body {{ margin:0; font-family:"Segoe UI",system-ui,sans-serif; background:transparent; }}
      .box {{ display:flex; flex-direction:column; gap:8px; }}
      .btn-row {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; }}
      button {{
        border:none; border-radius:8px; padding:8px 13px; cursor:pointer;
        font:600 13px "Segoe UI",system-ui,sans-serif; color:#fff; background:#0f766e;
        transition:background .15s ease;
      }}
      button:hover {{ background:#115e59; }}
      button.stop {{ background:#475569; }}
      button.stop:hover {{ background:#334155; }}
      .status {{
        font-size:12.5px; color:#475569; line-height:1.35;
        padding:6px 9px; border-radius:7px; background:#f8fafc; border:1px solid #e2e8f0;
      }}
      .status.on {{ color:#166534; background:#ecfdf5; border-color:#bbf7d0; font-weight:600; }}
      .status.warn {{ color:#9a3412; background:#fff7ed; border-color:#fed7aa; font-weight:600; }}
    </style>
    </head><body>
    <div class="box">
      <div class="btn-row">
        <button id="btnEnable" type="button">🔊 Bật và thử âm thanh (Tiếng Việt)</button>
        <button id="btnMute" type="button" class="stop">🔇 Ngắt tiếng</button>
      </div>
      <div id="status" class="status">Bấm để kiểm tra loa và bật giọng đọc tiếng Việt (vi-VN) trước khi demo.</div>
    </div>
    <script>
      {_MANAGER_BOOTSTRAP_JS}
      const mgr = getParkingAudioManager();
      const statusEl = document.getElementById("status");
      const sampleText = {json.dumps(TEST_VOICE_TEXT, ensure_ascii=False)};
      const sampleAudioUrl = {json.dumps(sample_audio_url, ensure_ascii=False)};
      const currentRunId = {json.dumps(run_id, ensure_ascii=False)};

      function syncLabel() {{
        if (mgr.enabled) {{
          statusEl.className = "status on";
          statusEl.textContent = sampleAudioUrl
            ? "✓ Đã bật loa · Giọng đọc tiếng Việt (vi-VN)"
            : "✓ Đã bật loa · Giọng tiếng Việt hệ thống";
        }}
      }}
      syncLabel();

      document.getElementById("btnEnable").addEventListener("click", () => {{
        mgr.ensureRun(currentRunId);
        const res = mgr.speakManual(sampleText, sampleAudioUrl);
        statusEl.className = res.ok ? "status on" : "status warn";
        statusEl.textContent = res.ok ? `✓ ${{res.msg}}` : res.msg;
      }});

      document.getElementById("btnMute").addEventListener("click", () => {{
        mgr.queue = [];
        mgr.stopCurrent();
        statusEl.className = "status";
        statusEl.textContent = "Đã dừng lời đang phát và xóa hàng đợi âm thanh.";
      }});
    </script>
    </body></html>
    """
    components.html(html, height=84)


def dispatch_audio_commands(commands: list[dict[str, Any]], nonce: int | str = 0) -> None:
    """Attach Vietnamese MP3 data URLs to speak commands and execute in the browser audio manager."""
    if not commands:
        return
    enriched: list[dict[str, Any]] = []
    for cmd in commands:
        item = dict(cmd)
        if item.get("action") == "speak" and item.get("text"):
            item["audio_url"] = synthesize_vietnamese_audio_data_url(str(item["text"]))
        enriched.append(item)

    payload = json.dumps(enriched, ensure_ascii=False)
    html = f"""
    <!doctype html><html><head><meta charset="utf-8" /></head>
    <body style="margin:0;padding:0;overflow:hidden;">
    <!-- nonce:{nonce} -->
    <script>
      {_MANAGER_BOOTSTRAP_JS}
      const mgr = getParkingAudioManager();
      const cmds = {payload};
      for (const c of cmds) {{
        if (c.action === "reset") {{
          mgr.resetRun(c.run_id);
        }} else if (c.action === "speak") {{
          mgr.enqueue(c.run_id, Number(c.event_id), c.text, c.audio_url || null);
        }} else if (c.action === "cancel") {{
          mgr.cancelEvents(c.run_id, c.event_ids || []);
        }}
      }}
    </script>
    </body></html>
    """
    components.html(html, height=0)


def render_replay_speech_button(
    speech_text: str,
    *,
    button_label: str = "🔊 Đọc lại cảnh báo",
    height: int = 42,
) -> None:
    """Render an inline browser button that replays genuine Vietnamese MP3 speech via direct click."""
    if not speech_text:
        return
    audio_url = synthesize_vietnamese_audio_data_url(speech_text)
    html = f"""
    <!doctype html><html lang="vi"><head><meta charset="utf-8" />
    <style>
      body {{ margin:0; font-family:"Segoe UI",system-ui,sans-serif; background:transparent; }}
      .row {{ display:flex; align-items:center; gap:8px; }}
      button {{
        border:1px solid #dc2626; background:#fff1f2; color:#b91c1c;
        font:600 12.5px "Segoe UI",system-ui,sans-serif;
        padding:6px 12px; border-radius:7px; cursor:pointer;
      }}
      button:hover {{ background:#ffe4e6; }}
      .msg {{ font-size:12px; color:#475569; }}
    </style></head><body>
    <div class="row">
      <button id="replayBtn" type="button">{button_label}</button>
      <span id="msg" class="msg"></span>
    </div>
    <script>
      {_MANAGER_BOOTSTRAP_JS}
      const text = {json.dumps(speech_text, ensure_ascii=False)};
      const audioUrl = {json.dumps(audio_url, ensure_ascii=False)};
      document.getElementById("replayBtn").addEventListener("click", () => {{
        const mgr = getParkingAudioManager();
        const res = mgr.speakManual(text, audioUrl);
        document.getElementById("msg").textContent = res.ok ? "Đang đọc tiếng Việt..." : res.msg;
      }});
    </script>
    </body></html>
    """
    components.html(html, height=height)
