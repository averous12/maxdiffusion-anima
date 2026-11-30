"""The civitai download 403, pinned as a test.

Measured on the live route before the fix:
    UA only                                      -> 206 (works)
    UA + Authorization: Bearer (what the code sent) -> 400 InvalidRequest,
                                                      "Missing x-amz-content-sha256"
    UA + Bearer, header stripped on the cross-host hop -> 206

So the failure is not the token and not the URL: civitai 307-redirects the download to a
pre-signed R2 URL, urllib copies every header onto that hop, and R2 reads the stray
Authorization as an AWS SigV4 attempt. This test reproduces the hop locally, with no
network and no token, and checks both halves of the contract:

  * cross-host redirect -> Authorization dropped (the fix)
  * same-host redirect  -> Authorization kept (do not over-correct)

Run: PYTHONPATH=src:scripts python ops/test_lora_download_auth.py
"""
from __future__ import annotations

import os
import shutil
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]

import add_lora  # noqa: E402

PASS = FAIL = 0
SEEN = {}


def check(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"PASS {name}")
    else:
        FAIL += 1
        print(f"FAIL {name} {detail}")


class _Target(BaseHTTPRequestHandler):
    """The storage host: records headers, serves bytes."""

    def do_GET(self):
        # self.headers is an email.message.Message: case-insensitive. Copying it into a
        # plain dict would lose that, so normalise the keys here.
        SEEN[self.path.split("?")[0]] = {k.lower(): v for k, v in self.headers.items()}
        body = b"\x00" * 32
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


class _SameHostRedirect(BaseHTTPRequestHandler):
    """Redirects /start -> /file on the SAME port, which is a same-netloc hop."""

    def do_GET(self):
        if self.path.startswith("/file"):
            SEEN["/same/file"] = {k.lower(): v for k, v in self.headers.items()}
            body = b"\x00" * 32
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(307)
        self.send_header("Location", "/file")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *a):
        pass


class _Redirector(BaseHTTPRequestHandler):
    host = ""

    def do_GET(self):
        self.send_response(307)
        self.send_header("Location", f"http://127.0.0.1:{self.host}{self.path}")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *a):
        pass


def serve(handler):
    srv = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def main():
    target, tport = serve(_Target)
    # A redirector on a DIFFERENT port counts as a different host: port is part of netloc,
    # which is exactly the hop urllib performs on a real CDN redirect.
    redir_a, aport = serve(_Redirector)
    _Redirector.host = str(tport)

    work = os.path.join(HERE, "_dl_test")
    os.makedirs(work, exist_ok=True)

    # 1. the handler under test: cross-host hop must not carry the credential
    url = f"http://127.0.0.1:{aport}/model/x.safetensors?token=secret"
    opener = urllib.request.build_opener(add_lora._StripAuthOnRedirect())
    req = urllib.request.Request(url, headers={"User-Agent": "ua-probe",
                                               "Authorization": "Bearer secret"})
    try:
        with opener.open(req, timeout=10) as r:
            body = r.read()
        check("cross-host redirect is followed", len(body) == 32, f"{len(body)} bytes")
    except Exception as e:
        check("cross-host redirect is followed", False, f"{type(e).__name__}: {e}")
    got = SEEN.get("/model/x.safetensors", {})
    check("storage host did NOT receive Authorization", "authorization" not in got,
          str(sorted(got)[:6]))
    check("storage host still received the User-Agent", "user-agent" in got, str(sorted(got)))

    # 2. a same-host redirect keeps the credential (no over-correction)
    SEEN.clear()
    same, sport = serve(_SameHostRedirect)
    opener2 = urllib.request.build_opener(add_lora._StripAuthOnRedirect())
    req2 = urllib.request.Request(f"http://127.0.0.1:{sport}/start",
                                  headers={"User-Agent": "ua-probe",
                                           "Authorization": "Bearer secret"})
    try:
        with opener2.open(req2, timeout=10) as r:
            body2 = r.read()
        check("same-host redirect still downloads", len(body2) == 32, f"{len(body2)} bytes")
    except Exception as e:
        check("same-host redirect still downloads", False, f"{type(e).__name__}: {e}")
    got2 = SEEN.get("/same/file", {})
    check("same-host redirect KEEPS Authorization",
          got2.get("authorization") == "Bearer secret", str(sorted(got2)))

    # 3. the URL builder still keeps fileId + token (the part that was NOT broken)
    os.environ["ANIMA_CIVITAI_TOKEN"] = "tok123"
    add_lora.CIVITAI_TOKEN = "tok123"
    dl, name = add_lora.resolve_url(
        "https://civitai.red/api/download/models/2901967?fileId=2779870")
    check("civitai.red host preserved", dl.startswith("https://civitai.red/"), dl[:50])
    check("fileId preserved", "fileId=2779870" in dl, dl[-40:])
    check("token kept in the query", "token=tok123" in dl)

    # 4. header policy per provider
    h_civ = add_lora._download_headers("https://civitai.red/api/download/models/1?token=x")
    h_hf = add_lora._download_headers("https://huggingface.co/a/b/resolve/main/c.safetensors")
    check("civitai request carries the Bearer on its first hop",
          h_civ.get("Authorization", "").startswith("Bearer"), str(h_civ.get("Authorization"))[:12])
    check("huggingface request keeps its own Bearer policy",
          "Authorization" in h_hf or not add_lora.HF_TOKEN,
          "HF_TOKEN unset locally, so no header is correct")

    for srv in (target, redir_a, same):
        srv.shutdown()
    shutil.rmtree(work, ignore_errors=True)
    print(f"LORA_DL_AUTH {PASS}/{PASS + FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())