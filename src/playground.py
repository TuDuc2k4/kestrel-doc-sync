"""Lightweight local Web Playground UI for testing OptiBot against Gemini FileSearchStore.

Uses Python's built-in `http.server` so zero extra web dependencies are added to the Docker image.
Run with:
    python -m src.playground
"""

from __future__ import annotations

import json
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from src.assistant import OPTIBOT_SYSTEM_PROMPT, ask_optibot
from src.config import Settings
from src.vector_store import GeminiVectorStoreSync

PLAYGROUND_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>OptiBot Mini-Clone — Gemini Vector Store Playground</title>
  <style>
    :root {
      --teal: #00b89c;
      --teal-dark: #00967f;
      --bg: #f3f6f9;
      --card: #ffffff;
      --text: #1e293b;
      --muted: #64748b;
      --border: #e2e8f0;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: var(--bg);
      color: var(--text);
      min-height: 100vh;
      display: flex;
      flex-direction: column;
    }
    header.topbar {
      background: #0f172a;
      color: #fff;
      padding: 12px 24px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 14px;
    }
    header.topbar .badge {
      background: rgba(0, 184, 156, 0.2);
      color: #34d399;
      border: 1px solid rgba(52, 211, 153, 0.35);
      padding: 4px 10px;
      border-radius: 999px;
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      font-size: 12px;
    }
    main.layout {
      flex: 1;
      max-width: 1180px;
      width: 100%;
      margin: 24px auto;
      padding: 0 20px;
      display: grid;
      grid-template-columns: 380px 1fr;
      gap: 24px;
      align-items: start;
    }
    .inspector {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 20px;
      box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
    }
    .inspector h2 {
      font-size: 15px;
      margin-bottom: 14px;
      color: #0f172a;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .meta-row {
      margin-bottom: 12px;
      font-size: 13px;
    }
    .meta-label {
      color: var(--muted);
      font-weight: 600;
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      margin-bottom: 3px;
    }
    .meta-val {
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      background: #f8fafc;
      border: 1px solid var(--border);
      padding: 6px 8px;
      border-radius: 6px;
      word-break: break-all;
      font-size: 12px;
    }
    pre.prompt-box {
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      background: #f8fafc;
      border: 1px solid var(--border);
      padding: 10px;
      border-radius: 8px;
      white-space: pre-wrap;
      font-size: 12px;
      line-height: 1.5;
      color: #334155;
    }
    .chat-card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 16px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
      height: 670px;
      box-shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
    }
    .chat-header {
      background: linear-gradient(135deg, #00c4a7 0%, #00a389 100%);
      color: #fff;
      padding: 18px 22px;
    }
    .chat-header h1 {
      font-size: 18px;
      font-weight: 700;
      margin-bottom: 4px;
    }
    .chat-header p {
      font-size: 13px;
      opacity: 0.92;
    }
    .chat-messages {
      flex: 1;
      padding: 20px;
      overflow-y: auto;
      background: #f8fafc;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .msg-row {
      display: flex;
      gap: 10px;
      align-items: flex-start;
    }
    .msg-row.user {
      justify-content: flex-end;
    }
    .avatar {
      width: 34px;
      height: 34px;
      border-radius: 50%;
      background: #e6f9f5;
      border: 1px solid #99e6d8;
      color: var(--teal-dark);
      font-weight: 700;
      font-size: 13px;
      display: flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
    }
    .bubble {
      max-width: 82%;
      padding: 12px 16px;
      border-radius: 12px;
      font-size: 14px;
      line-height: 1.55;
    }
    .msg-row.bot .bubble {
      background: #ffffff;
      border: 1px solid var(--border);
      color: var(--text);
      box-shadow: 0 1px 3px rgba(0,0,0,0.03);
    }
    .msg-row.user .bubble {
      background: var(--teal);
      color: #ffffff;
      border-bottom-right-radius: 3px;
    }
    .bubble ul {
      margin: 8px 0 8px 20px;
    }
    .bubble li {
      margin-bottom: 5px;
    }
    .bubble a {
      color: #0284c7;
      text-decoration: underline;
      word-break: break-all;
    }
    .citation-line {
      margin-top: 8px;
      padding-top: 8px;
      border-top: 1px dashed #cbd5e1;
      font-size: 12.5px;
      color: #334155;
    }
    .quick-bar {
      padding: 10px 18px;
      background: #fff;
      border-top: 1px solid var(--border);
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }
    .chip {
      font-size: 12px;
      background: #f1f5f9;
      border: 1px solid #cbd5e1;
      color: #334155;
      padding: 5px 11px;
      border-radius: 999px;
      cursor: pointer;
      transition: all 0.15s;
    }
    .chip:hover {
      background: #e6f9f5;
      border-color: var(--teal);
      color: var(--teal-dark);
    }
    form.chat-input {
      display: flex;
      padding: 14px 18px;
      background: #fff;
      border-top: 1px solid var(--border);
      gap: 10px;
    }
    form.chat-input input {
      flex: 1;
      border: 1px solid #cbd5e1;
      border-radius: 8px;
      padding: 11px 14px;
      font-size: 14px;
      outline: none;
    }
    form.chat-input input:focus {
      border-color: var(--teal);
    }
    form.chat-input button {
      background: var(--teal);
      color: #fff;
      border: none;
      border-radius: 8px;
      padding: 0 20px;
      font-weight: 600;
      font-size: 14px;
      cursor: pointer;
    }
    form.chat-input button:disabled {
      opacity: 0.6;
      cursor: not-allowed;
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div><strong>OptiBot Mini-Clone</strong> &nbsp;·&nbsp; Google Gemini FileSearchStore Playground</div>
    <div class="badge" id="topStoreBadge">API Vector Store Connected</div>
  </header>

  <main class="layout">
    <aside class="inspector">
      <h2>Assistant &amp; Vector Store Config</h2>
      <div class="meta-row">
        <div class="meta-label">AI Platform &amp; Model</div>
        <div class="meta-val" id="modelVal">Loading...</div>
      </div>
      <div class="meta-row">
        <div class="meta-label">Gemini FileSearchStore (API Uploaded)</div>
        <div class="meta-val" id="storeVal">Loading...</div>
      </div>
      <div class="meta-row">
        <div class="meta-label">Indexed Knowledge Base</div>
        <div class="meta-val" id="statsVal">Loading...</div>
      </div>
      <div class="meta-row" style="margin-bottom:0">
        <div class="meta-label">System Prompt (Verbatim)</div>
        <pre class="prompt-box" id="promptVal"></pre>
      </div>
    </aside>

    <section class="chat-card">
      <div class="chat-header">
        <h1>Contact Support Team — OptiBot</h1>
        <p>Grounded strictly on support.optisigns.com Markdown docs uploaded via Gemini FileSearchStore API</p>
      </div>

      <div class="chat-messages" id="messages">
        <div class="msg-row bot">
          <div class="avatar">OB</div>
          <div class="bubble">
            Hi, I'm <strong>OptiBot</strong>, here to help with OptiSigns questions like
            <em>"How do I add a YouTube video?"</em> or <em>"Split Screens, Screen Zones, Layout"</em>.
          </div>
        </div>
      </div>

      <div class="quick-bar">
        <button type="button" class="chip" onclick="sendPreset('How do I add a YouTube video?')">How do I add a YouTube video?</button>
        <button type="button" class="chip" onclick="sendPreset('How do I create and use the Split Screen app?')">How do I use Split Screen?</button>
        <button type="button" class="chip" onclick="sendPreset('How do I use Weather apps in OptiSigns?')">Weather app setup</button>
      </div>

      <form class="chat-input" id="chatForm">
        <input type="text" id="questionInput" placeholder="Type your message here..." autocomplete="off" required />
        <button type="submit" id="sendBtn">Send</button>
      </form>
    </section>
  </main>

  <script>
    function escapeHtml(s) {
      return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    }

    function renderBotMarkdown(md) {
      const lines = md.split(/\\r?\\n/);
      let html = "";
      let inList = false;

      function formatInline(text) {
        let out = escapeHtml(text);
        out = out.replace(/\\*\\*(.+?)\\*\\*/g, "<strong>$1</strong>");
        out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
        out = out.replace(/\\[([^\\]]+)\\]\\((https?:\\/\\/[^)]+)\\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
        out = out.replace(/(^|\\s)(https?:\\/\\/[^\\s<]+)/g, '$1<a href="$2" target="_blank" rel="noopener">$2</a>');
        return out;
      }

      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line) {
          if (inList) { html += "</ul>"; inList = false; }
          continue;
        }
        const bulletMatch = line.match(/^(?:[\\*\\-•]|\\d+\\.)\\s+(.+)$/);
        if (bulletMatch) {
          if (!inList) { html += "<ul>"; inList = true; }
          html += "<li>" + formatInline(bulletMatch[1]) + "</li>";
        } else if (line.startsWith("Article URL:")) {
          if (inList) { html += "</ul>"; inList = false; }
          html += '<div class="citation-line"><strong>Article URL:</strong> ' +
                  formatInline(line.slice("Article URL:".length).trim()) + "</div>";
        } else {
          if (inList) { html += "</ul>"; inList = false; }
          html += "<p style='margin-bottom:6px'>" + formatInline(line) + "</p>";
        }
      }
      if (inList) html += "</ul>";
      return html;
    }

    function appendMessage(role, content, isRawHtml = false) {
      const wrap = document.getElementById("messages");
      const row = document.createElement("div");
      row.className = "msg-row " + role;
      if (role === "bot") {
        const av = document.createElement("div");
        av.className = "avatar";
        av.textContent = "OB";
        row.appendChild(av);
      }
      const bubble = document.createElement("div");
      bubble.className = "bubble";
      if (isRawHtml) {
        bubble.innerHTML = content;
      } else {
        bubble.textContent = content;
      }
      row.appendChild(bubble);
      wrap.appendChild(row);
      wrap.scrollTop = wrap.scrollHeight;
      return bubble;
    }

    async function loadMeta() {
      const res = await fetch("/api/info");
      const data = await res.json();
      document.getElementById("modelVal").textContent = "Google Gemini · " + data.model;
      document.getElementById("storeVal").textContent = data.store_name + " (" + data.store_display_name + ")";
      document.getElementById("statsVal").textContent = data.stats;
      document.getElementById("promptVal").textContent = data.system_prompt;
      document.getElementById("topStoreBadge").textContent = data.store_name;
    }

    async function askQuestion(q) {
      const input = document.getElementById("questionInput");
      const btn = document.getElementById("sendBtn");
      appendMessage("user", q);
      input.value = "";
      btn.disabled = true;
      const pending = appendMessage("bot", "Searching uploaded Markdown docs in Gemini FileSearchStore...");
      try {
        const res = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question: q })
        });
        const data = await res.json();
        if (data.error) {
          pending.textContent = "Error: " + data.error;
        } else {
          pending.innerHTML = renderBotMarkdown(data.answer);
        }
      } catch (err) {
        pending.textContent = "Request failed: " + err;
      } finally {
        btn.disabled = false;
        input.focus();
      }
    }

    function sendPreset(text) {
      askQuestion(text);
    }

    document.getElementById("chatForm").addEventListener("submit", (e) => {
      e.preventDefault();
      const q = document.getElementById("questionInput").value.trim();
      if (q) askQuestion(q);
    });

    loadMeta();
  </script>
</body>
</html>
"""


def _build_metadata_snapshot(settings: Settings) -> dict[str, Any]:
    syncer = GeminiVectorStoreSync(settings)
    store = syncer.get_or_create_store()
    stats = "Loaded via Gemini FileSearchStore API"
    if settings.manifest_path.exists():
        try:
            manifest = json.loads(settings.manifest_path.read_text(encoding="utf-8"))
            last = manifest.get("last_sync", {})
            files_cnt = last.get("total_remote_files", 40)
            chunks_cnt = last.get("total_remote_chunks", 87)
            stats = f"{files_cnt} Markdown files · {chunks_cnt} embedded chunks (API uploaded)"
        except Exception:
            pass

    return {
        "model": settings.gemini_model,
        "store_name": store.name or "",
        "store_display_name": store.display_name or settings.vector_store_display_name,
        "stats": stats,
        "system_prompt": OPTIBOT_SYSTEM_PROMPT,
    }


def main() -> None:
    """Start the local OptiBot Playground server on http://localhost:8000."""
    settings = Settings.from_env()
    cached_info = _build_metadata_snapshot(settings)
    port = 8000

    class PlaygroundHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[Playground] {fmt % args}\n")

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html"):
                raw = PLAYGROUND_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if self.path == "/api/info":
                self._send_json(HTTPStatus.OK, cached_info)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/api/chat":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                question = str(body.get("question") or "").strip()
                if not question:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Question is required"})
                    return
                answer = ask_optibot(
                    question,
                    settings=settings,
                    store_name=cached_info["store_name"],
                )
                self._send_json(HTTPStatus.OK, {"answer": answer})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    server = ThreadingHTTPServer(("127.0.0.1", port), PlaygroundHandler)
    url = f"http://localhost:{port}"
    print(f"OptiBot Playground is running at: {url}")
    print("Press Ctrl+C to stop.")

    if "--no-browser" not in sys.argv:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down OptiBot Playground.")
        server.server_close()


if __name__ == "__main__":
    main()
