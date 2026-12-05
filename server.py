import os
import re
import sys
import uuid
import time
import shutil
import asyncio
import mimetypes
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import unquote, urlparse

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks, Body
from fastapi.responses import HTMLResponse, FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from converter import (
    BASE_DIR, UPLOAD_DIR, OUTPUT_DIR,
    ConversionJob, get_allowed_targets, get_category, FORMAT_CATEGORIES
)

app = FastAPI(title="Offline File Converter")

@app.get("/api/health")
async def health():
    return {"service": "offline-file-converter", "directory": str(BASE_DIR)}

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory jobs dictionary
JOBS: Dict[str, ConversionJob] = {}

# Files fetched from URLs via /api/fetch-url, keyed by fetch_id. They live
# in UPLOAD_DIR alongside local uploads, so the regular cleanup routine
# (files older than 2 hours) reclaims them too.
FETCHED: Dict[str, Dict[str, Any]] = {}

# The app advertises no file size limits for local files, but a URL fetch
# still needs a sane ceiling so a bad link can't fill the disk: 2 GB.
FETCH_MAX_BYTES = 2 * 1024 * 1024 * 1024
FETCH_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/126.0.0.0 Safari/537.36"
)

# Content-Type -> extension, used as one signal for what a fetched URL
# actually is (magic bytes are the other, stronger signal).
CONTENT_TYPE_EXTS = {
    "image/jpeg": "jpg", "image/png": "png", "image/webp": "webp",
    "image/avif": "avif", "image/gif": "gif", "image/bmp": "bmp",
    "image/x-ms-bmp": "bmp", "image/tiff": "tiff",
    "image/x-icon": "ico", "image/vnd.microsoft.icon": "ico",
    "image/svg+xml": "svg", "image/heic": "heic", "image/heif": "heif",
    "audio/mpeg": "mp3", "audio/wav": "wav", "audio/x-wav": "wav",
    "audio/flac": "flac", "audio/aac": "aac", "audio/ogg": "ogg",
    "audio/opus": "opus", "audio/mp4": "m4a", "audio/x-m4a": "m4a",
    "audio/aiff": "aiff", "audio/x-aiff": "aiff",
    "audio/x-ms-wma": "wma",
    "video/mp4": "mp4", "video/webm": "webm", "video/quicktime": "mov",
    "video/x-matroska": "mkv", "video/x-msvideo": "avi",
    "video/x-flv": "flv", "video/x-ms-wmv": "wmv", "video/x-m4v": "m4v",
    "application/pdf": "pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/epub+zip": "epub",
    "text/markdown": "md", "text/plain": "txt",
}

def _sniff_ext(head: bytes) -> Optional[str]:
    """Identify a format from magic bytes. Returns an extension, a
    tiebreak marker (__ebml__ / __ogg__ / __zip__) for container formats
    that need a second signal, or None when nothing matches."""
    if head[:3] == b"\xff\xd8\xff":
        return "jpg"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if head[:4] == b"RIFF" and len(head) >= 12:
        kind = head[8:12]
        if kind == b"WEBP":
            return "webp"
        if kind == b"WAVE":
            return "wav"
        if kind == b"AVI ":
            return "avi"
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return "__ebml__"  # WebM or MKV
    if len(head) >= 12 and head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in (b"avif", b"avis"):
            return "avif"
        if brand in (b"heic", b"heix", b"hevc", b"heim", b"heis", b"mif1", b"msf1"):
            return "heic"
        if brand == b"M4A ":
            return "m4a"
        if brand == b"M4V ":
            return "m4v"
        if brand == b"qt  ":
            return "mov"
        return "mp4"
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    if head[:4] == b"\x00\x00\x01\x00":
        return "ico"
    if head[:2] == b"BM":
        return "bmp"
    if head[:4] == b"%PDF":
        return "pdf"
    if head[:4] == b"fLaC":
        return "flac"
    if head[:4] == b"OggS":
        return "__ogg__"  # OGG Vorbis or Opus
    if head[:3] == b"ID3" or head[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return "mp3"
    if head[:2] in (b"\xff\xf1", b"\xff\xf9"):
        return "aac"
    if head[:4] == b"FORM" and len(head) >= 12 and head[8:12] in (b"AIFF", b"AIFC"):
        return "aiff"
    if head[:4] == b"PK\x03\x04":
        return "__zip__"  # DOCX or EPUB
    # Text formats have no magic bytes; look at the markup itself.
    text_head = head[:2048].decode("utf-8", errors="ignore").lstrip("\ufeff \t\r\n").lower()
    if text_head.startswith("<") and "<svg" in text_head:
        return "svg"
    if text_head.startswith("<!doctype html") or text_head.startswith("<html"):
        return "html"
    return None

def _detect_fetch_ext(head: bytes, content_type: str, url_ext: str) -> Optional[str]:
    """Decide what a fetched file really is. Magic bytes win; the
    Content-Type breaks ties for containers and covers formats with no
    magic bytes; the URL's own extension is the last resort."""
    ct = (content_type or "").split(";")[0].strip().lower()
    ct_ext = CONTENT_TYPE_EXTS.get(ct)
    sniffed = _sniff_ext(head)
    if sniffed == "__ebml__":
        return "webm" if (ct_ext == "webm" or url_ext == "webm") else "mkv"
    if sniffed == "__ogg__":
        return "opus" if ct_ext == "opus" else "ogg"
    if sniffed == "__zip__":
        if ct_ext in ("docx", "epub"):
            return ct_ext
        if url_ext in ("docx", "epub"):
            return url_ext
        return None
    if sniffed:
        return sniffed
    if ct_ext == "txt" and url_ext in ("md", "markdown", "rst"):
        return url_ext
    if ct_ext:
        return ct_ext
    if url_ext in FORMAT_CATEGORIES:
        return url_ext
    return None

# Serve static assets
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

@app.get("/", response_class=HTMLResponse)
async def get_index():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return HTMLResponse(content=index_file.read_text(encoding="utf-8"))
    return HTMLResponse("<h3>Converter UI loading...</h3>")

@app.get("/api/targets")
async def get_targets(filename: str):
    return get_allowed_targets(filename)

@app.post("/api/fetch-url")
def fetch_url(payload: dict = Body(...)):
    """Download a file from a URL into the uploads area so it can be
    queued and converted exactly like a local file. The real format is
    detected from the response (Content-Type + magic bytes), never from
    the URL's extension alone."""
    raw_url = (payload or {}).get("url", "")
    url = raw_url.strip() if isinstance(raw_url, str) else ""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise HTTPException(status_code=400, detail="That doesn't look like a valid http(s) link.")

    fetch_id = uuid.uuid4().hex[:10]
    temp_path = UPLOAD_DIR / f"{fetch_id}_fetching.part"
    total = 0
    head = b""
    content_type = ""
    final_url = url
    try:
        req = urllib.request.Request(url, headers={
            "User-Agent": FETCH_USER_AGENT,
            "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,"
                      "video/*,audio/*,application/pdf,*/*;q=0.8",
        })
        with urllib.request.urlopen(req, timeout=30) as resp:
            content_type = resp.headers.get("Content-Type", "")
            final_url = resp.geturl()
            length = resp.headers.get("Content-Length")
            try:
                if length and int(length) > FETCH_MAX_BYTES:
                    raise HTTPException(status_code=413, detail="That file is larger than the 2 GB fetch limit.")
            except ValueError:
                pass
            with open(temp_path, "wb") as out:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    if len(head) < 8192:
                        head += chunk[:8192 - len(head)]
                    total += len(chunk)
                    if total > FETCH_MAX_BYTES:
                        raise HTTPException(status_code=413, detail="That file is larger than the 2 GB fetch limit.")
                    out.write(chunk)
    except HTTPException:
        temp_path.unlink(missing_ok=True)
        raise
    except urllib.error.HTTPError as e:
        temp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"The site refused the download (HTTP {e.code} {e.reason}).")
    except Exception as e:
        temp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Couldn't download that link: {e}")

    if total == 0:
        temp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="That link returned an empty file.")

    final_path = unquote(urlparse(final_url).path)
    url_ext = Path(final_path).suffix.lower().lstrip(".")
    ext = _detect_fetch_ext(head, content_type, url_ext)
    ct_main = (content_type or "").split(";")[0].strip().lower()
    if ext in ("html", "htm") or (ext is None and ct_main == "text/html"):
        temp_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail="That link leads to a web page (HTML), not a downloadable file. "
                   "Paste a direct link to the file itself."
        )
    if ext is None or ext not in FORMAT_CATEGORIES:
        temp_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail="Couldn't recognize a supported media or document format at that link."
        )

    raw_name = Path(final_path).name or "download"
    stem = Path(raw_name).stem or "download"
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")[:120] or "download"
    filename = f"{stem}.{ext}"
    saved_path = UPLOAD_DIR / f"{fetch_id}_{filename}"
    temp_path.rename(saved_path)

    FETCHED[fetch_id] = {
        "path": str(saved_path),
        "filename": filename,
        "size": total,
        "created": time.time(),
    }
    return {
        "fetch_id": fetch_id,
        "filename": filename,
        "size": total,
        "input_ext": ext,
        "category": get_category(ext),
        "source_url": final_url,
    }

@app.get("/api/fetched/{fetch_id}")
async def get_fetched_file(fetch_id: str):
    entry = FETCHED.get(fetch_id)
    if not entry or not Path(entry["path"]).exists():
        raise HTTPException(status_code=404, detail="Fetched file not found")
    media_type = mimetypes.guess_type(entry["filename"])[0] or "application/octet-stream"
    return FileResponse(
        path=entry["path"],
        filename=entry["filename"],
        media_type=media_type
    )

def _home_scoped_path(raw: str) -> Path:
    """Resolve a path for the Mac file browser, confined to the user's
    home folder — the browser can only reach files Andrew himself could
    pick in Finder."""
    home = Path.home()
    p = Path(raw).expanduser() if raw else home
    p = p.resolve()
    if p != home and home not in p.parents:
        raise HTTPException(status_code=403, detail="Browsing is limited to your home folder.")
    return p

@app.get("/api/browse")
async def browse(path: str = ""):
    """List a folder on this Mac so the page can offer 'Open from Mac…':
    when a file is picked this way the server knows its real path, and
    the finished conversion is saved back beside the original."""
    target = _home_scoped_path(path)
    if not target.is_dir():
        raise HTTPException(status_code=400, detail="That folder no longer exists.")
    home = Path.home()
    entries = []
    for child in sorted(target.iterdir(), key=lambda c: (not c.is_dir(), c.name.lower())):
        if child.name.startswith("."):
            continue
        try:
            if child.is_dir():
                entries.append({
                    "name": child.name, "path": str(child),
                    "is_dir": True, "size": None, "ext": "",
                })
            elif child.is_file():
                ext = child.suffix.lower().lstrip(".")
                if ext in FORMAT_CATEGORIES:
                    entries.append({
                        "name": child.name, "path": str(child),
                        "is_dir": False, "size": child.stat().st_size, "ext": ext,
                    })
        except Exception:
            continue
    roots = []
    for label, sub in (("Home", ""), ("Desktop", "Desktop"),
                       ("Downloads", "Downloads"), ("Documents", "Documents"),
                       ("Pictures", "Pictures")):
        rp = home / sub
        if rp.is_dir():
            roots.append({"label": label, "path": str(rp)})
    return {
        "path": str(target),
        "parent": str(target.parent) if target != home else None,
        "entries": entries,
        "roots": roots,
    }

@app.get("/api/mac-file")
async def mac_file(path: str):
    """Serve a Mac-picked file inline so the page can probe its
    duration / corners exactly like a local pick."""
    p = _home_scoped_path(path)
    if not p.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    if p.suffix.lower().lstrip(".") not in FORMAT_CATEGORIES:
        raise HTTPException(status_code=400, detail="Unsupported file type")
    media_type = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
    return FileResponse(path=str(p), media_type=media_type)

@app.post("/api/convert")
async def start_conversion(
    file: Optional[UploadFile] = File(None),
    source_fetch_id: Optional[str] = Form(None),
    source_path: Optional[str] = Form(None),
    target_ext: str = Form(...),
    start_time: Optional[float] = Form(None),
    end_time: Optional[float] = Form(None),
    audio_bitrate: Optional[str] = Form(None),
    delete_source: bool = Form(True),
    remove_background: bool = Form(False),
    crop_to_content: bool = Form(False),
    rounded_corners: bool = Form(False),
):
    job_id = uuid.uuid4().hex[:10]
    job_source_dir: Optional[str] = None

    if source_path:
        # File picked directly on this Mac via /api/browse: copy it into
        # this job's input slot and remember its folder, so the finished
        # output can be written back beside the original.
        src = _home_scoped_path(source_path)
        if not src.is_file():
            raise HTTPException(
                status_code=400,
                detail="That file no longer exists on this Mac."
            )
        if src.suffix.lower().lstrip(".") not in FORMAT_CATEGORIES:
            raise HTTPException(status_code=400, detail="That file type isn't supported.")
        safe_name = src.name
        input_path = UPLOAD_DIR / f"{job_id}_{safe_name}"
        shutil.copyfile(src, input_path)
        job_source_dir = str(src.parent)
    elif source_fetch_id:
        # File already on disk from /api/fetch-url: copy it into this
        # job's own input slot, leaving the fetched original available
        # for another conversion.
        entry = FETCHED.get(source_fetch_id)
        if not entry or not Path(entry["path"]).exists():
            raise HTTPException(
                status_code=400,
                detail="That fetched file is no longer available — add the link again."
            )
        safe_name = entry["filename"]
        input_path = UPLOAD_DIR / f"{job_id}_{safe_name}"
        shutil.copyfile(entry["path"], input_path)
    else:
        if not file or not file.filename:
            raise HTTPException(status_code=400, detail="No filename provided")

        safe_name = Path(file.filename).name
        input_path = UPLOAD_DIR / f"{job_id}_{safe_name}"

        # Stream upload to disk (efficient for giant files, no memory limit)
        with open(input_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

    job = ConversionJob(
        job_id=job_id,
        input_path=input_path,
        target_ext=target_ext,
        original_filename=safe_name,
        start_time=start_time,
        end_time=end_time,
        audio_bitrate=audio_bitrate,
        delete_source=delete_source,
        remove_background=remove_background,
        crop_to_content=crop_to_content,
        rounded_corners=rounded_corners,
        source_dir=job_source_dir,
    )
    JOBS[job_id] = job

    # Run in background worker thread
    thread = threading.Thread(target=job.run, daemon=True)
    thread.start()

    return job.to_dict()

@app.get("/api/jobs/{job_id}/stream")
async def stream_job_progress(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    async def event_generator():
        import json
        last_progress = -1
        last_status = ""
        while True:
            data = job.to_dict()
            yield f"data: {json.dumps(data)}\n\n"
            
            if job.status in ("completed", "error", "cancelled"):
                break
            await asyncio.sleep(0.3)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )

@app.get("/api/jobs/{job_id}")
async def get_job_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.to_dict()

@app.post("/api/jobs/{job_id}/pause")
async def pause_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    success = job.pause()
    return {"success": success, "job": job.to_dict()}

@app.post("/api/jobs/{job_id}/resume")
async def resume_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    success = job.resume()
    return {"success": success, "job": job.to_dict()}

@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    success = job.cancel()
    return {"success": success, "job": job.to_dict()}

@app.get("/api/jobs/{job_id}/download")
async def download_file(job_id: str):
    job = JOBS.get(job_id)
    if not job or not job.output_path.exists():
        raise HTTPException(status_code=404, detail="Output file not found")
    return FileResponse(
        path=str(job.output_path),
        filename=job.output_filename,
        media_type="application/octet-stream"
    )

# Cleanup background routine
def cleanup_old_files():
    while True:
        try:
            now = time.time()
            # Clean files older than 2 hours
            for p in list(UPLOAD_DIR.glob("*")) + list(OUTPUT_DIR.glob("*")):
                if p.is_file() and (now - p.stat().st_mtime > 7200):
                    p.unlink(missing_ok=True)
        except Exception:
            pass
        time.sleep(600)

threading.Thread(target=cleanup_old_files, daemon=True).start()

if __name__ == "__main__":
    import uvicorn
    # Same shared mkcert pair + if-present pattern as the AI Tutor and
    # launch.py: HTTPS when ~/.mkcert/localhost.pem + localhost-key.pem
    # exist, plain HTTP otherwise.
    _cert = Path.home() / ".mkcert" / "localhost.pem"
    _key = Path.home() / ".mkcert" / "localhost-key.pem"
    _ssl = ({"ssl_certfile": str(_cert), "ssl_keyfile": str(_key)}
            if _cert.exists() and _key.exists() else {})
    uvicorn.run("server:app", host="0.0.0.0", port=8091, log_level="info", **_ssl)
