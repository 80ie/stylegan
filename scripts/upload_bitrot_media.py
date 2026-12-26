#!/usr/bin/env python3
"""Batch-uploads animefaces-512-bitrot Q89..Q85 walk videos and latent seed folders
to Folium MediaWiki using a single authenticated session."""
import http.cookiejar
import json
import mimetypes
import os
import sys
import time
import urllib.parse
import urllib.request
import uuid


def load_creds(creds_path: str | None = None) -> tuple[str, str]:
    if creds_path is None:
        xdg = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
        creds_path = os.environ.get("WIKI_SYNC_CREDENTIALS") or os.path.join(xdg, "wiki-sync", "credentials")
    login_user = login_pass = ""
    with open(creds_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            k, _, v = line.partition("=")
            k = k.strip()
            if k == "login":
                login_user = v
            elif k == "password":
                login_pass = v
    if not login_user or not login_pass:
        raise RuntimeError(f"Missing login/password in {creds_path}")
    return login_user, login_pass


class WikiSession:
    def __init__(self, wiki_url: str = "http://127.0.0.1:8080"):
        self.api_url = wiki_url.rstrip("/") + "/api.php"
        jar = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
        user, pwd = load_creds()
        tok = self.get({"action": "query", "meta": "tokens", "type": "login"})["query"]["tokens"]["logintoken"]
        res = self.post({"action": "login", "lgname": user, "lgpassword": pwd, "lgtoken": tok})
        if res.get("login", {}).get("result") != "Success":
            raise RuntimeError(f"Login failed: {res}")
        self.csrf = self.get({"action": "query", "meta": "tokens", "type": "csrf"})["query"]["tokens"]["csrftoken"]

    def get(self, params: dict) -> dict:
        q = urllib.parse.urlencode({**params, "format": "json", "formatversion": "2"})
        with self.opener.open(f"{self.api_url}?{q}", timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if "error" in data:
            raise RuntimeError(f"API error: {data['error']}")
        return data

    def post(self, params: dict) -> dict:
        body = urllib.parse.urlencode({**params, "format": "json", "formatversion": "2"}).encode("utf-8")
        req = urllib.request.Request(self.api_url, data=body, method="POST")
        with self.opener.open(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if "error" in data:
            raise RuntimeError(f"API error: {data['error']}")
        return data

    def upload(self, file_path: str, filename: str, text: str, comment: str) -> dict:
        ctype = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        boundary = "----BitrotUpload" + uuid.uuid4().hex
        parts: list[bytes] = []
        fields = {
            "action": "upload",
            "filename": filename,
            "text": text,
            "comment": comment,
            "ignorewarnings": "1",
            "token": self.csrf,
            "format": "json",
            "formatversion": "2",
        }
        for k, v in fields.items():
            parts.append(
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
                f"{v}\r\n".encode("utf-8")
            )
        with open(file_path, "rb") as f:
            raw = f.read()
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n".encode("utf-8")
            + raw
            + b"\r\n"
        )
        parts.append(f"--{boundary}--\r\n".encode("utf-8"))
        req = urllib.request.Request(
            self.api_url,
            data=b"".join(parts),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with self.opener.open(req, timeout=300) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if "error" in data:
            raise RuntimeError(f"Upload error for {filename}: {data['error']}")
        if data.get("upload", {}).get("result") != "Success":
            raise RuntimeError(f"Upload failed for {filename}: {data}")
        return data["upload"]


def main():
    root = "/home/deer/projects/stylegan/outputs/animefaces-512-bitrot"
    qualities = [89, 88, 87, 86, 85]
    ws = WikiSession()
    t0 = time.time()
    uploaded = 0

    for q_idx, q in enumerate(qualities):
        q_dir = os.path.join(root, f"Q{q}")
        if not os.path.isdir(q_dir):
            raise FileNotFoundError(f"Missing folder {q_dir}")
        files = sorted(os.listdir(q_dir))
        mp4s = [f for f in files if f.endswith(".mp4")]
        pngs = [f for f in files if f.endswith(".png")]
        assert len(mp4s) == 1, f"Expected 1 mp4 in {q_dir}, got {mp4s}"

        # Sort keys: {{Created}} sorts newest first (later timestamp = earlier in gallery).
        # Give Q89 -> 02:29:xx, Q88 -> 02:28:xx, ..., Q85 -> 02:25:xx so Q89..Q85 appear in order,
        # and walk video gets :59 so it sits first in its folder!
        minute = 29 - q_idx

        mp4 = mp4s[0]
        mp4_text = (
            f"{{{{Created|2026-12-25 02:{minute:02d}:59}}}}\n"
            f"Seamless looping latent walk of [[Shaders/StyleGAN/animefaces-512-bitrot]] at JPEG quality <code>Q={q}</code> (4:4:4, float24 header preserved).\n"
            f"[[Category:Archive/StyleGAN]]\n"
            f"[[Category:Archive/StyleGAN/Bitrot Q{q}]]"
        )
        ws.upload(os.path.join(q_dir, mp4), mp4, mp4_text, f"Upload animefaces-512-bitrot Q={q} latent walk")
        uploaded += 1
        print(f"Uploaded video: {mp4}", flush=True)

        for idx, png in enumerate(pngs):
            sec = max(0, 50 - idx)
            png_text = (
                f"{{{{Created|2026-12-25 02:{minute:02d}:{sec:02d}}}}}\n"
                f"Latent sample of [[Shaders/StyleGAN/animefaces-512-bitrot]] at JPEG quality <code>Q={q}</code> (4:4:4, float24 header preserved).\n"
                f"[[Category:Archive/StyleGAN/Bitrot Q{q}]]"
            )
            ws.upload(os.path.join(q_dir, png), png, png_text, f"Upload animefaces-512-bitrot Q={q} latent sample")
            uploaded += 1
        print(f"Uploaded {len(pngs)} latent PNGs for Q={q} (total={uploaded}, elapsed={time.time()-t0:.1f}s)", flush=True)

    print(f"DONE: uploaded {uploaded} files in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
