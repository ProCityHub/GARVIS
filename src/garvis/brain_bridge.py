"""Local-only conversational bridge for GARVIS's existing Qwen runtime.

Created for the ProCityHub / GARVIS project directed by Adrien D. Thomas.
This is a *conversation-only* interface: no network research, device tools,
GitHub writes, or protected external actions are exposed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .local_language_runtime import LocalLanguageRuntime, LocalRuntimeConfig

MAX_REQUEST_BYTES = 16_384
MAX_PROMPT_CHARS = 8_000
_ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
_HOST = re.compile(r"^(?:localhost|127\\.0\\.0\\.1)(?::[0-9]{1,5})?$")

PAGE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GARVIS Local Conversation</title>
<style>
body{font-family:system-ui,sans-serif;max-width:42rem;margin:auto;padding:1.2rem;background:#131821;color:#f2f5fa}
h1{font-size:1.5rem}p{color:#c1ccda}#log{min-height:15rem;border:1px solid #526070;
border-radius:.8rem;padding:1rem;margin:1rem 0;white-space:pre-wrap;overflow-wrap:anywhere}
.turn{margin:.7rem 0}label{display:block}textarea{width:100%;box-sizing:border-box;
min-height:5rem;background:#242e3b;color:white;border:1px solid #71819a;border-radius:.4rem;padding:.7rem}
button{background:#d9e5fa;color:#101827;border:0;border-radius:.5rem;padding:.7rem 1rem;
font-size:1rem;margin:.5rem .25rem .5rem 0}button:disabled{opacity:.5}
</style>
<h1>GARVIS — local conversation</h1>
<p>Runs only on this device. Replies come from the configured local model.
Speech recognition availability depends on your browser and may use its provider's service.</p>
<div id="status" role="status">Checking local model…</div>
<div id="log" aria-live="polite"></div>
<label for="prompt">Your message</label>
<textarea id="prompt" placeholder="Talk to GARVIS…"></textarea>
<button id="send">Send</button><button id="mic">Microphone</button>
<label><input id="speak" type="checkbox" checked> Speak GARVIS replies</label>
<script>
"use strict";
const input=document.getElementById("prompt"),log=document.getElementById("log"),
      status=document.getElementById("status"),send=document.getElementById("send"),
      mic=document.getElementById("mic"),speak=document.getElementById("speak");
const sessionKey="garvis.local.session.v1";
let session=sessionStorage.getItem(sessionKey);
if(!session){session=crypto.randomUUID();sessionStorage.setItem(sessionKey,session);}
function append(who,words){const d=document.createElement("div");d.className="turn";
d.textContent=who+": "+words;log.appendChild(d);d.scrollIntoView({block:"nearest"});}
async function health(){
 try{const r=await fetch("/api/garvis/v1/health",{cache:"no-store"});
 const j=await r.json();status.textContent=j.ready?"Local model found":"Model or engine not installed"; }
 catch(_){status.textContent="Bridge unavailable";}
}
async function submit(){
 const value=input.value.trim();if(!value)return;
 send.disabled=true;mic.disabled=true;append("You",value);input.value="";
 const request_id=crypto.randomUUID();
 try {
 const r=await fetch("/api/garvis/v1/think",{method:"POST",
 headers:{"Content-Type":"application/json"},
 body:JSON.stringify({request_id,session_id:session,modality:"text",
 transcript:value,requested_capability:"respond"})});
 const j=await r.json();
 if(!r.ok || j.status!=="OK" || typeof j.output!=="string"){
 append("GARVIS",j.reason||"Conversation unavailable");return;
 }
 append("GARVIS",j.output);
 if(speak.checked && "speechSynthesis" in window){
 window.speechSynthesis.cancel();
 window.speechSynthesis.speak(new SpeechSynthesisUtterance(j.output));
 }
 }catch(_){append("GARVIS","The local bridge is not responding.");}
 finally{send.disabled=false;mic.disabled=false;}
}
send.addEventListener("click",submit);
input.addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();submit();}});
const Recognition=window.SpeechRecognition||window.webkitSpeechRecognition;
if(!Recognition){mic.disabled=true;mic.title="Speech recognition unsupported in this browser";}
else{mic.addEventListener("click",()=>{
 const recognition=new Recognition();recognition.lang="en-CA";recognition.interimResults=false;
 recognition.onresult=e=>{input.value=e.results[0][0].transcript;submit();};
 recognition.onerror=e=>append("Speech input","Unavailable: "+e.error);
 recognition.start();
});}
health();
</script></html>"""


def _valid_id(value: Any) -> bool:
    return isinstance(value, str) and _ID.fullmatch(value) is not None


def make_handler(root: Path):
    """Build a handler bound to a single local repository checkout."""
    root = root.resolve()

    class Handler(BaseHTTPRequestHandler):
        server_version = "GARVIS-Local-Bridge/1"

        def _headers(self, code: int, content_type: str, length: int) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy",
                             "default-src 'none'; script-src 'unsafe-inline'; "
                             "style-src 'unsafe-inline'; connect-src 'self'")
            self.end_headers()

        def _send(self, code: int, data: dict[str, Any]) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self._headers(code, "application/json; charset=utf-8", len(body))
            self.wfile.write(body)

        def _local_request(self) -> bool:
            host = self.headers.get("Host", "")
            if _HOST.fullmatch(host) is None:
                return False
            # Block cross-origin browser attempts against the loopback service.
            origin = self.headers.get("Origin")
            if origin and origin != "http://" + host:
                return False
            return True

        def do_GET(self) -> None:
            if not self._local_request():
                self._send(403, {"status": "DENIED", "reason": "Local origin required"})
                return
            path = urlsplit(self.path).path
            if path == "/api/garvis/v1/health":
                config = LocalRuntimeConfig.from_environment(root)
                try:
                    config.validate()
                    ready = True
                except (ValueError, OSError):
                    ready = False
                self._send(200, {"status": "OK", "ready": ready,
                                 "mode": "local-only", "model_loaded": False})
            elif path == "/":
                body = PAGE.encode("utf-8")
                self._headers(200, "text/html; charset=utf-8", len(body))
                self.wfile.write(body)
            else:
                self._send(404, {"status": "NOT_FOUND"})

        def do_POST(self) -> None:
            if not self._local_request():
                self._send(403, {"status": "DENIED", "reason": "Local origin required"})
                return
            if urlsplit(self.path).path != "/api/garvis/v1/think":
                self._send(404, {"status": "NOT_FOUND"})
                return
            if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
                self._send(415, {"status": "INVALID_REQUEST", "reason": "JSON required"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if length < 2 or length > MAX_REQUEST_BYTES:
                self._send(413, {"status": "INVALID_REQUEST", "reason": "Invalid request size"})
                return
            try:
                packet = json.loads(self.rfile.read(length).decode("utf-8"))
            except (ValueError, UnicodeError):
                self._send(400, {"status": "INVALID_REQUEST", "reason": "Malformed JSON"})
                return
            if not isinstance(packet, dict):
                self._send(400, {"status": "INVALID_REQUEST", "reason": "Object required"})
                return
            request_id = packet.get("request_id")
            session_id = packet.get("session_id", "default")
            prompt = packet.get("transcript")
            modality = packet.get("modality", "text")
            if (not _valid_id(request_id) or not _valid_id(session_id)
                    or not isinstance(prompt, str) or not prompt.strip()
                    or len(prompt) > MAX_PROMPT_CHARS
                    or modality not in ("text", "voice")
                    or packet.get("requested_capability", "respond") != "respond"
                    or packet.get("frame_ref") is not None):
                self._send(400, {"status": "INVALID_REQUEST",
                                 "reason": "Unsupported or invalid conversation request"})
                return
            try:
                config = LocalRuntimeConfig.from_environment(root)
                runtime = LocalLanguageRuntime(config, repository_root=root,
                                               session_id=session_id)
                # No capability broker/tool dispatch through this endpoint.
                answer = runtime.respond(prompt)
            except (OSError, RuntimeError, ValueError):
                self._send(503, {"status": "UNAVAILABLE", "request_id": request_id,
                                 "reason": "Local model or memory unavailable"})
                return
            self._send(200, {"status": "OK", "brain": "GARVIS_LOCAL_QWEN",
                             "request_id": request_id, "session_id": session_id,
                             "output": answer, "execution_performed": False})

        def log_message(self, format: str, *args: object) -> None:
            # Do not log prompts, browser identifiers, or query strings.
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="GARVIS local-only conversation bridge")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if not (1 <= args.port <= 65535):
        parser.error("port must be from 1 through 65535")
    server = HTTPServer(("127.0.0.1", args.port), make_handler(args.repo))
    print(f"GARVIS conversation: http://127.0.0.1:{args.port}")
    print("Only local browser requests are accepted; no remote actions are exposed.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
