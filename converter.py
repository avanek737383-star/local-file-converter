import os
import re
import sys
import json
import math
import time
import signal
import shutil
import asyncio
import threading
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional, Callable

# Directories
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Append-only all-time conversion history (one JSON object per completed
# conversion). Lives outside outputs/ so stats survive output cleanup.
HISTORY_FILE = BASE_DIR / "conversion-history.jsonl"

# ---- descriptive output naming -------------------------------------------
# A finished conversion is renamed after what is actually in the file:
# OCR text for images first, then a meaningful slug already present in
# the source name, then — for images whose name says nothing either — a
# vision description of the picture itself, and only then a cleaned
# source name. Watermark/store words, generic filler, and digit-junk
# tokens never make it into a name.
_OCR_STOPWORDS = {
    "the", "and", "for", "with", "from", "this", "that", "are", "was",
    "were", "has", "have", "had", "not", "but", "all", "can", "you",
    "your", "our", "their", "its", "it", "in", "on", "of", "to", "a",
    "an", "at", "by", "is", "be", "or", "as",
}
_NAME_JUNK_WORDS = {
    # stock / watermark sources
    "shutterstock", "dreamstime", "alamy", "istock", "istockphoto",
    "getty", "gettyimages", "depositphotos", "123rf", "vectorstock",
    "watermark", "preview", "com", "www", "http", "https",
    # generic filler
    "source", "img", "image", "images", "photo", "pic", "picture",
    "file", "files", "download", "downloads", "untitled", "temp",
    "tmp", "converted", "output", "copy",
}

# Words that name a container, not content. A finished name built ONLY
# from these (plus the junk words above) describes nothing — e.g. a
# textless photo uploaded as "images.jpg" — so descriptive_stem never
# ships one on its own (see _ensure_descriptive).
_GENERIC_ONLY_WORDS = _NAME_JUNK_WORDS | {
    "screenshot", "scan", "scanned", "capture", "document", "doc",
    "page", "media", "video", "audio", "clip",
}

def _tesseract_bin() -> Optional[str]:
    for cand in (shutil.which("tesseract"), "/opt/homebrew/bin/tesseract",
                 "/usr/local/bin/tesseract", "/usr/bin/tesseract"):
        if cand and Path(cand).exists():
            return cand
    return None

def _ocr_image_text(image_path: Path) -> str:
    """Best-effort OCR of a raster image via the tesseract CLI. Returns
    '' on any failure — naming must never break a conversion."""
    try:
        tess = _tesseract_bin()
        if not tess:
            return ""
        from PIL import Image
        img = Image.open(image_path)
        img = img.convert("RGB")
        img.thumbnail((1600, 1600))
        tmp = OUTPUT_DIR / f"ocr_{int(time.time() * 1000)}.png"
        img.save(tmp, format="PNG")
        try:
            res = subprocess.run(
                [tess, str(tmp), "stdout", "--psm", "11"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, timeout=30,
            )
            return res.stdout or ""
        finally:
            tmp.unlink(missing_ok=True)
    except Exception:
        return ""

def _ocr_slug(text: str) -> str:
    """Slugify the dominant words of OCR text: most frequent first,
    displayed in reading order. Needs at least two usable words, or one
    substantial repeated word, before it counts as a real description."""
    words = re.findall(r"[a-z]+", (text or "").lower())
    counts: Dict[str, int] = {}
    first: Dict[str, int] = {}
    for i, w in enumerate(words):
        if len(w) < 3 or w in _OCR_STOPWORDS or w in _NAME_JUNK_WORDS:
            continue
        counts[w] = counts.get(w, 0) + 1
        first.setdefault(w, i)
    if not counts:
        return ""
    ranked = sorted(counts, key=lambda w: (-counts[w], first[w]))[:8]
    if len(ranked) == 1 and counts[ranked[0]] < 2 and len(ranked[0]) < 6:
        return ""
    ranked.sort(key=lambda w: first[w])
    return "-".join(ranked)[:64].strip("-")

def _meaningful_slug(stem: str) -> str:
    """Keep the descriptive words already in a source filename, dropping
    digit-junk (e.g. '260nw', '2402061575') and generic filler tokens."""
    kept = []
    for tok in re.split(r"[^A-Za-z0-9]+", stem or ""):
        low = tok.lower()
        if not low or low in _NAME_JUNK_WORDS:
            continue
        if any(ch.isdigit() for ch in tok):
            continue
        if len(low) < 3:
            continue
        kept.append(low)
    if not kept:
        return ""
    if len(kept) == 1 and len(kept[0]) < 5:
        return ""
    return "-".join(kept[:8])[:64].strip("-")

def _cleaned_stem(stem: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "-", stem or "").strip("-").lower()
    return cleaned or "converted"

def _ensure_descriptive(slug: str) -> str:
    """Floor for finished names: if every word in the slug is a generic
    container word ('images', 'screenshot', 'converted', ...), the name
    says nothing about the file. Append the conversion date so it at
    least distinguishes this file from the next textless 'images.jpg'."""
    tokens = [t for t in re.split(r"[^a-z0-9]+", (slug or "").lower()) if t]
    if tokens and all(t in _GENERIC_ONLY_WORDS for t in tokens):
        return f"{slug}-{time.strftime('%Y-%m-%d')}"
    return slug

# ---- vision naming -------------------------------------------------------
# Last descriptive resort for images: when neither the picture's text
# (OCR) nor its filename says anything, look at the picture itself.
# Tier 1 is a vision-language model in the local LM Studio, if one is
# ever loaded there; tier 2 is the Mac's built-in Vision classification
# (scripts/vision_labels.swift), which needs no model download. Every
# failure falls through silently — naming must never stall or break a
# conversion, so each backend gets a short timeout.

_VISION_MODEL_HINTS = (
    "llava", "bakllava", "moondream", "vision", "internvl", "pixtral",
    "cogvlm", "minicpm-v", "qwen2-vl", "qwen2.5-vl", "qwen3-vl",
    "lfm2-vl", "lfm2.5-vl", "-vl-", "-vl", "_vl", "glm-4v",
)

# VNClassifyImageRequest taxonomy entries that describe the taxonomy
# rather than the photo, or merely restate a stronger label ("adult"
# next to "people"). Dropped before slug-building.
_VISION_LABEL_JUNK = {
    "structure", "material", "conveyance", "portal", "raw_glass",
    "wood_processed", "adult", "teen",
}

def _slugify_caption(text: str) -> str:
    """Content words of a one-sentence caption, in order, as a slug."""
    words = []
    for w in re.findall(r"[a-z]+", (text or "").lower()):
        if len(w) < 3 or w in _OCR_STOPWORDS or w in _NAME_JUNK_WORDS:
            continue
        if w not in words:
            words.append(w)
    return "-".join(words[:8])[:64].strip("-")

def _lmstudio_vision_caption(image_path: Path) -> str:
    """One-sentence caption from a vision-capable model served by the
    local LM Studio, or '' when none is available. The instance here
    normally serves text-only models, which the hint list skips; if a
    VL model is ever added, this tier wakes up on its own."""
    import base64
    import io
    import urllib.request
    base = "http://127.0.0.1:1234"
    try:
        with urllib.request.urlopen(base + "/v1/models", timeout=3) as r:
            models = [m.get("id", "") for m in json.load(r).get("data", [])]
    except Exception:
        return ""
    model = next((m for m in models
                  if any(h in m.lower() for h in _VISION_MODEL_HINTS)), None)
    if not model:
        return ""
    try:
        from PIL import Image
        img = Image.open(image_path).convert("RGB")
        img.thumbnail((768, 768))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=70)
        data_url = ("data:image/jpeg;base64,"
                    + base64.b64encode(buf.getvalue()).decode())
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": (
                    "Describe this image in one short, factual sentence "
                    "naming the main subjects and the setting, suitable "
                    "for turning into a filename.")},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]}],
            "max_tokens": 60,
        }
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=45) as r:
            body = json.load(r)
        return body["choices"][0]["message"]["content"] or ""
    except Exception:
        return ""

def _macos_vision_labels(image_path: Path):
    """(identifier, confidence) pairs from VNClassifyImageRequest via
    the Swift helper in scripts/. [] on any failure, including hosts
    without Swift or the Vision framework."""
    try:
        helper = BASE_DIR / "scripts" / "vision_labels.swift"
        swift = shutil.which("swift")
        if not helper.exists() or not swift:
            return []
        from PIL import Image
        img = Image.open(image_path).convert("RGB")
        img.thumbnail((1024, 1024))
        tmp = OUTPUT_DIR / f"vision_{int(time.time() * 1000)}.png"
        img.save(tmp, format="PNG")
        try:
            res = subprocess.run(
                [swift, str(helper), str(tmp)],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, timeout=30,
            )
        finally:
            tmp.unlink(missing_ok=True)
        labels = []
        for line in (res.stdout or "").splitlines():
            ident, _, conf = line.partition("\t")
            try:
                labels.append((ident.strip(), float(conf)))
            except ValueError:
                continue
        return labels
    except Exception:
        return []

def _labels_slug(labels) -> str:
    """Slug from Vision classification labels, most confident first."""
    words = []
    for ident, conf in labels:
        if conf < 0.10 or ident in _VISION_LABEL_JUNK:
            continue
        for w in ident.split("_"):
            if w == "other" or len(w) < 3:
                continue
            if w in _OCR_STOPWORDS or w in _NAME_JUNK_WORDS:
                continue
            if w not in words:
                words.append(w)
        if len(words) >= 8:
            break
    if len(words) < 2:
        return ""
    return "-".join(words[:8])[:64].strip("-")

def _vision_slug(image_path: Path) -> str:
    """Describe an image by looking at it: LM Studio vision model
    first, macOS Vision classification second. '' when neither helps."""
    caption = _lmstudio_vision_caption(image_path)
    if caption:
        slug = _slugify_caption(caption)
        if slug:
            return slug
    return _labels_slug(_macos_vision_labels(image_path))

def descriptive_stem(original_filename: str, input_path: Path) -> str:
    """The descriptive stem for a finished conversion. For raster
    images: OCR text first, then meaningful words in the source name,
    then a vision description of the picture itself. The last resort
    for every file is a cleaned source name."""
    stem = Path(original_filename).stem
    ext = input_path.suffix.lower().lstrip(".") if input_path else ""
    if ext in ("png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp", "gif"):
        slug = _ocr_slug(_ocr_image_text(input_path))
        if slug:
            return _ensure_descriptive(slug)
        named = _meaningful_slug(stem)
        if named:
            return _ensure_descriptive(named)
        seen = _vision_slug(input_path)
        if seen:
            return _ensure_descriptive(seen)
    return _ensure_descriptive(_meaningful_slug(stem) or _cleaned_stem(stem))

# Format definitions and compatible categories
FORMAT_CATEGORIES = {
    # Images
    "png": "image",
    "jpg": "image",
    "jpeg": "image",
    "webp": "image",
    "avif": "image",
    "gif": "image",
    "bmp": "image",
    "tiff": "image",
    "tif": "image",
    "ico": "image",
    "heic": "image",
    "heif": "image",
    "svg": "image",
    
    # Audio
    "mp3": "audio",
    "wav": "audio",
    "flac": "audio",
    "aac": "audio",
    "ogg": "audio",
    "m4a": "audio",
    "opus": "audio",
    "aiff": "audio",
    "wma": "audio",
    
    # Video
    "mp4": "video",
    "mkv": "video",
    "mov": "video",
    "webm": "video",
    "avi": "video",
    "flv": "video",
    "wmv": "video",
    "m4v": "video",
    
    # Documents
    "pdf": "document",
    "docx": "document",
    "md": "document",
    "markdown": "document",
    "html": "document",
    "htm": "document",
    "txt": "document",
    "epub": "document",
    "rst": "document",
}

# Target formats available per input category
TARGET_FORMATS = {
    "image": [
        {"ext": "png", "label": "PNG (Lossless)", "desc": "Great for graphics & web"},
        {"ext": "svg", "label": "SVG (Vector Graphic)", "desc": "Scalable vector graphic (VTracer vectorized)"},
        {"ext": "jpg", "label": "JPEG / JPG", "desc": "Standard compressed photo"},
        {"ext": "webp", "label": "WebP", "desc": "Next-gen web format, small size"},
        {"ext": "avif", "label": "AVIF", "desc": "High efficiency next-gen image"},
        {"ext": "gif", "label": "GIF", "desc": "Simple animations / graphics"},
        {"ext": "ico", "label": "ICO (Favicon)", "desc": "Icon format (sizes 16-256)"},
        {"ext": "tiff", "label": "TIFF", "desc": "Lossless uncompressed print format"},
        {"ext": "bmp", "label": "BMP", "desc": "Standard Windows bitmap"},
        {"ext": "pdf", "label": "PDF Document", "desc": "Wrap image into PDF page"},
    ],
    "audio": [
        {"ext": "mp3", "label": "MP3 (320 kbps)", "desc": "Universal audio format"},
        {"ext": "wav", "label": "WAV (Lossless 16-bit)", "desc": "Uncompressed studio audio"},
        {"ext": "flac", "label": "FLAC (Lossless)", "desc": "Compressed lossless audio"},
        {"ext": "m4a", "label": "M4A (AAC 256 kbps)", "desc": "Apple / modern web standard"},
        {"ext": "ogg", "label": "OGG Vorbis", "desc": "Open audio format"},
        {"ext": "opus", "label": "OPUS", "desc": "Ultra-efficient voice & audio"},
        {"ext": "aac", "label": "AAC", "desc": "Advanced Audio Coding"},
        {"ext": "aiff", "label": "AIFF", "desc": "Apple uncompressed audio"},
    ],
    "video": [
        {"ext": "mp4", "label": "MP4 (H.264 / AAC)", "desc": "Hardware-accelerated universal video"},
        {"ext": "webm", "label": "WebM (VP9 / Opus)", "desc": "Open-source web video standard"},
        {"ext": "mov", "label": "QuickTime MOV", "desc": "Apple native video container"},
        {"ext": "mkv", "label": "Matroska MKV", "desc": "Flexible container with subtitle support"},
        {"ext": "avi", "label": "AVI", "desc": "Legacy video container"},
        {"ext": "gif", "label": "Animated GIF (HQ Palette)", "desc": "Smooth optimized animation"},
        {"ext": "mp3", "label": "Extract Audio (MP3 320k)", "desc": "Rip audio track to MP3"},
        {"ext": "wav", "label": "Extract Audio (WAV)", "desc": "Rip audio track to lossless WAV"},
    ],
    "document": [
        {"ext": "pdf", "label": "PDF Document", "desc": "Print-ready universal document"},
        {"ext": "docx", "label": "Word Document (DOCX)", "desc": "Editable Microsoft Word doc"},
        {"ext": "html", "label": "HTML Page", "desc": "Clean web document"},
        {"ext": "md", "label": "Markdown (MD)", "desc": "Lightweight plaintext markdown"},
        {"ext": "txt", "label": "Plain Text (TXT)", "desc": "Clean raw text extraction"},
        {"ext": "epub", "label": "EPUB E-Book", "desc": "Standard e-reader format"},
    ]
}

def get_category(ext: str) -> str:
    cleaned = ext.lower().lstrip(".")
    return FORMAT_CATEGORIES.get(cleaned, "other")

def get_allowed_targets(filename: str) -> Dict[str, Any]:
    ext = Path(filename).suffix.lower().lstrip(".")
    category = get_category(ext)
    targets = TARGET_FORMATS.get(category, [])
    # Return all targets for this category so same format is allowed (e.g. PNG -> PNG with bg removal)
    return {
        "input_ext": ext,
        "category": category,
        "targets": targets
    }

def get_media_duration(file_path: Path) -> Optional[float]:
    """Get duration in seconds using ffprobe"""
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(file_path)
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        dur = float(res.stdout.strip())
        return dur if dur > 0 else None
    except Exception:
        return None

class ConversionJob:
    def __init__(
        self,
        job_id: str,
        input_path: Path,
        target_ext: str,
        original_filename: str,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        audio_bitrate: Optional[str] = None,
        delete_source: bool = True,
        remove_background: bool = False,
        crop_to_content: bool = False,
        rounded_corners: bool = False,
        source_dir: Optional[str] = None,
    ):
        self.job_id = job_id
        self.input_path = input_path
        self.target_ext = target_ext.lower().lstrip(".")
        self.original_filename = original_filename
        self.start_time = start_time
        self.end_time = end_time
        self.audio_bitrate = audio_bitrate
        def _to_bool(val):
            if hasattr(val, "default"):
                val = val.default
            if isinstance(val, bool):
                return val
            return str(val).lower() in ("true", "1", "yes")

        self.delete_source = _to_bool(delete_source)
        self.remove_background = _to_bool(remove_background)
        self.crop_to_content = _to_bool(crop_to_content)
        self.rounded_corners = _to_bool(rounded_corners)
        
        stem = Path(original_filename).stem
        self.output_filename = f"{stem}.{self.target_ext}"
        self.output_path = OUTPUT_DIR / f"{job_id}_{self.output_filename}"

        # Set when the source file was picked directly on this Mac via
        # /api/browse: the finished output is written back beside the
        # source file on completion (see _finalize_output).
        self.source_dir: Optional[Path] = Path(source_dir) if source_dir else None
        self.saved_path: Optional[Path] = None
        self.saved_filename = ""

        # The output name is resolved up front, in parallel with the
        # conversion, so the job card can show the actual filename from
        # the moment the job exists instead of only at completion. The
        # card starts with a provisional name (the naming cascade's own
        # last-resort stem — pure string work, no file reads, no
        # inference) and the resolver thread swaps in the full cascade's
        # answer as soon as it lands; _finalize_output then reuses that
        # same stem, so the name shown while converting is the name
        # saved at the end, de-duplication suffix included.
        self._resolved_stem: Optional[str] = None
        provisional = _ensure_descriptive(_meaningful_slug(stem) or _cleaned_stem(stem))
        self.planned_output_filename = self._planned_name_for(provisional)
        self._name_thread = threading.Thread(target=self._resolve_output_name, daemon=True)
        self._name_thread.start()

        self.status = "queued" # queued, converting, paused, completed, error, cancelled
        self.progress = 0.0 # 0.0 - 100.0
        self.speed = "0.0x"
        self.fps = 0.0
        self.bitrate = ""
        self.time_encoded = "00:00:00"
        self.error_message = ""
        self.process: Optional[subprocess.Popen] = None
        self.is_paused = False
        self.total_duration: Optional[float] = None
        self.created_at = time.time()
        self.updated_at = time.time()
        
    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "filename": self.original_filename,
            "output_filename": self.output_filename,
            "planned_output_filename": self.planned_output_filename,
            "target_ext": self.target_ext,
            "remove_background": self.remove_background,
            "crop_to_content": self.crop_to_content,
            "rounded_corners": self.rounded_corners,
            "status": self.status,
            "progress": round(self.progress, 1),
            "speed": self.speed,
            "fps": self.fps,
            "bitrate": self.bitrate,
            "time_encoded": self.time_encoded,
            "is_paused": self.is_paused,
            "error_message": self.error_message,
            "download_url": f"/api/jobs/{self.job_id}/download" if self.status == "completed" else None,
            "saved_path": str(self.saved_path) if self.saved_path else None,
            "saved_dir": str(self.saved_path.parent) if self.saved_path else None,
            "saved_filename": self.saved_filename or None
        }

    def pause(self) -> bool:
        if self.process and self.status == "converting":
            try:
                os.kill(self.process.pid, signal.SIGSTOP)
                self.is_paused = True
                self.status = "paused"
                self.updated_at = time.time()
                return True
            except Exception as e:
                self.error_message = f"Failed to pause: {e}"
                return False
        return False

    def resume(self) -> bool:
        if self.process and self.status == "paused":
            try:
                os.kill(self.process.pid, signal.SIGCONT)
                self.is_paused = False
                self.status = "converting"
                self.updated_at = time.time()
                return True
            except Exception as e:
                self.error_message = f"Failed to resume: {e}"
                return False
        return False

    def cancel(self) -> bool:
        self.status = "cancelled"
        self.error_message = ""
        if self.process:
            try:
                if self.is_paused:
                    os.kill(self.process.pid, signal.SIGCONT)
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
            except Exception:
                pass
        self.cleanup_output()
        return True

    def cleanup_output(self):
        if self.output_path.exists():
            try:
                self.output_path.unlink()
            except Exception:
                pass

    # ---- progress helpers -------------------------------------------------
    # Progress is monotonic and capped at 99 while a job runs; only run()
    # may set 100, on actual completion. Long single blocking calls (rembg
    # inference, vtracer, pandoc) report through the "creep" helpers: while
    # the step runs, progress eases asymptotically toward the step's band
    # ceiling but never reaches it until the step really finishes, so the
    # bar keeps moving gradually instead of parking on one value.
    def _bump_progress(self, value: float):
        v = max(0.0, min(float(value), 99.0))
        if v > self.progress:
            self.progress = v
            self.updated_at = time.time()

    def _creep_progress(self, start: float, end: float, tau: float, is_alive: Callable[[], bool]):
        t0 = time.time()
        self._bump_progress(start)
        while is_alive():
            if self.status == "cancelled":
                break
            elapsed = time.time() - t0
            frac = 1.0 - math.exp(-elapsed / max(tau, 0.1))
            self._bump_progress(start + (end - start) * frac)
            time.sleep(0.15)

    def _run_blocking_with_creep(self, fn, start: float, end: float, tau: float = 3.0):
        """Run fn() in a worker thread, creeping progress across [start, end]
        while it blocks. Lands exactly on end when fn actually returns."""
        result: Dict[str, Any] = {}

        def _target():
            try:
                result["value"] = fn()
            except BaseException as e:  # re-raised in the caller thread
                result["error"] = e

        t = threading.Thread(target=_target, daemon=True)
        t.start()
        self._creep_progress(start, max(end - 0.5, start), tau, t.is_alive)
        t.join()
        if "error" in result:
            raise result["error"]
        self._bump_progress(end)
        return result.get("value")

    def _run_subprocess_with_creep(self, cmd, start: float, end: float, tau: float = 2.0):
        """Popen a subprocess, creeping progress across [start, end] while it
        runs. Raises RuntimeError with the stderr tail on failure."""
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self._creep_progress(start, max(end - 0.5, start), tau, lambda: proc.poll() is None)
        _, stderr_out = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"Command failed ({cmd[0]}): {(stderr_out or '')[-300:]}")
        self._bump_progress(end)

    def _trash_source_file(self):
        """Safely delete uploaded file and move matching original Mac file to Trash"""
        import hashlib

        file_hash = None
        file_size = None
        if self.input_path.exists():
            try:
                file_size = self.input_path.stat().st_size
                sha = hashlib.sha256()
                with open(self.input_path, "rb") as f:
                    for chunk in iter(lambda: f.read(65536), b""):
                        sha.update(chunk)
                file_hash = sha.hexdigest()
            except Exception:
                pass

            # Remove upload copy in converter uploads/
            try:
                self.input_path.unlink()
            except Exception:
                pass

        if not file_hash or file_size is None or file_size == 0:
            return

        # Find original file candidates on Mac using Spotlight (mdfind)
        candidates = []
        try:
            safe_query = self.original_filename.replace("'", "\\'")
            cmd = ["mdfind", f"kMDItemFSName == '{safe_query}'"]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=3)
            if res.returncode == 0:
                for line in res.stdout.splitlines():
                    p = Path(line.strip())
                    if p.is_file() and p not in candidates:
                        candidates.append(p)
        except Exception:
            pass

        # Check standard user directories directly
        for base in [Path.home() / "Desktop", Path.home() / "Downloads", Path.home() / "Documents"]:
            cand = base / self.original_filename
            if cand.is_file() and cand not in candidates:
                candidates.append(cand)

        # Match candidates by size, verify not in BASE_DIR, and verify SHA256 checksum
        for cand in candidates:
            try:
                resolved = cand.resolve()
                if str(BASE_DIR) in str(resolved):
                    continue
                if not cand.exists() or cand.stat().st_size != file_size:
                    continue

                c_sha = hashlib.sha256()
                with open(cand, "rb") as cf:
                    for chunk in iter(lambda: cf.read(65536), b""):
                        c_sha.update(chunk)
                if c_sha.hexdigest() == file_hash:
                    # Verified exact original file! Move to macOS Trash via Finder
                    escaped = str(resolved).replace('"', '\\"')
                    script = f'tell application "Finder" to delete (POSIX file "{escaped}" as alias)'
                    subprocess.run(["osascript", "-e", script], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception:
                continue

    def _record_history(self):
        """Append one JSON line per completed conversion to the all-time
        history log used by the portfolio stats sync. Never raises."""
        try:
            def _size(p):
                try:
                    return p.stat().st_size
                except Exception:
                    return None

            record = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "input_filename": self.original_filename,
                "input_ext": self.input_path.suffix.lower().lstrip("."),
                "input_bytes": _size(self.input_path),
                "output_filename": self.output_filename,
                "output_ext": self.target_ext,
                "output_bytes": _size(self.output_path),
            }
            with open(HISTORY_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        except Exception:
            pass

    def _predict_pages_zip(self) -> bool:
        """True when this job will land as a *_pages.zip: a PDF rendered
        to images with more than one page. Uses the same pdfinfo probe
        the conversion itself runs."""
        input_ext = self.input_path.suffix.lower().lstrip(".")
        if input_ext == "pdf" and self.target_ext in ("png", "jpg", "jpeg"):
            try:
                info = subprocess.run(["pdfinfo", str(self.input_path)],
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
                for ln in info.stdout.splitlines():
                    if ln.startswith("Pages:"):
                        return int(ln.split(":", 1)[1].strip()) > 1
            except Exception:
                pass
        return False

    def _predict_real_ext(self) -> str:
        """The extension the finished file will actually carry. Always
        the target ext, except a document converted to PDF with no
        Chrome available, which _run_doc_conversion lands as HTML."""
        input_ext = self.input_path.suffix.lower().lstrip(".")
        if get_category(input_ext) == "document" and self.target_ext == "pdf":
            chrome_app = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
            if not Path(chrome_app).exists():
                return "html"
        return self.target_ext

    def _deduped_name(self, name: str) -> str:
        """`name`, or name-2, name-3, ... — the first variant that does
        not already exist beside the source file. The exact rule the
        save path applies: never overwrite an existing file."""
        target = self.source_dir / name
        if not target.exists():
            return name
        fstem = Path(name).stem
        fext = Path(name).suffix
        n = 2
        while target.exists():
            target = self.source_dir / f"{fstem}-{n}{fext}"
            n += 1
        return target.name

    def _planned_name_for(self, desc_stem: str) -> str:
        """The full output filename for a descriptive stem, computed
        with the same rules _finalize_output applies at save time."""
        if self._predict_pages_zip():
            name = f"{desc_stem}_pages.zip"
        else:
            name = f"{desc_stem}.{self._predict_real_ext()}"
        if self.source_dir:
            name = self._deduped_name(name)
        return name

    def _resolve_output_name(self):
        """Run the descriptive naming cascade once, up front, and
        publish the resulting filename for the job card. Never raises:
        on any failure the provisional name simply stays."""
        try:
            desc = descriptive_stem(self.original_filename, self.input_path)
            if desc:
                self._resolved_stem = desc
                self.planned_output_filename = self._planned_name_for(desc)
        except Exception:
            pass

    def _finalize_output(self):
        """Rename the finished output after its content (OCR for images;
        see descriptive_stem) and, when the source was picked directly
        on this Mac, write a copy beside the source file — with a -2,
        -3, ... suffix if the name is taken, never overwriting. Never
        raises: a naming/save hiccup must not fail a good conversion.

        The descriptive stem comes from the resolver thread started at
        job creation (the cascade ran in parallel with the conversion,
        so the card could show the name from the start); this only
        waits for it if it is somehow still running, so the name shown
        while converting is the name saved here."""
        try:
            if self._name_thread is not None:
                self._name_thread.join(timeout=150)
            desc = self._resolved_stem
            if desc:
                if self.output_filename.endswith("_pages.zip"):
                    self.output_filename = f"{desc}_pages.zip"
                else:
                    real_ext = self.output_path.suffix.lstrip(".")
                    self.output_filename = f"{desc}.{real_ext}"
        except Exception:
            pass
        if self.source_dir:
            try:
                target = self.source_dir / self._deduped_name(self.output_filename)
                shutil.copyfile(self.output_path, target)
                self.saved_path = target
                self.saved_filename = target.name
                self.output_filename = target.name
            except Exception:
                self.saved_path = None
                self.saved_filename = ""

    def run(self):
        self.status = "converting"
        input_ext = self.input_path.suffix.lower().lstrip(".")
        target_ext = self.target_ext
        input_cat = get_category(input_ext)
        
        try:
            if input_cat in ("audio", "video") or target_ext in ("mp3", "wav", "flac", "aac", "ogg", "m4a", "opus", "mp4", "mkv", "mov", "webm", "avi", "gif"):
                self._run_ffmpeg_conversion(input_ext, target_ext)
            elif input_cat == "image":
                self._run_image_conversion(input_ext, target_ext)
            elif input_cat == "document":
                self._run_doc_conversion(input_ext, target_ext)
            else:
                raise ValueError(f"Unsupported conversion from .{input_ext} to .{target_ext}")
                
            if self.status != "cancelled":
                self._finalize_output()
                self.progress = 100.0
                self.status = "completed"
                self.updated_at = time.time()
                self._record_history()
                if self.delete_source:
                    self._trash_source_file()
        except Exception as e:
            if self.status != "cancelled":
                self.status = "error"
                self.error_message = str(e)
                self.cleanup_output()
                self.updated_at = time.time()

    def _run_ffmpeg_conversion(self, input_ext: str, target_ext: str):
        total = get_media_duration(self.input_path)
        if total:
            if self.start_time is not None and self.end_time is not None and self.end_time > self.start_time:
                self.total_duration = max(self.end_time - self.start_time, 0.1)
            elif self.start_time is not None:
                self.total_duration = max(total - self.start_time, 0.1)
            elif self.end_time is not None:
                self.total_duration = min(self.end_time, total)
            else:
                self.total_duration = total
        else:
            self.total_duration = None

        cmd = ["ffmpeg", "-y", "-hide_banner", "-nostats"]
        if self.start_time is not None and self.start_time > 0:
            cmd += ["-ss", str(self.start_time)]
        if self.end_time is not None and self.end_time > 0:
            cmd += ["-to", str(self.end_time)]
        cmd += ["-i", str(self.input_path)]
        
        ab = self.audio_bitrate if (self.audio_bitrate and self.audio_bitrate.endswith("k")) else None

        # Audio extraction or conversion
        if target_ext == "mp3":
            cmd += ["-vn", "-c:a", "libmp3lame", "-b:a", ab or "320k"]
        elif target_ext == "wav":
            cmd += ["-vn", "-c:a", "pcm_s16le"]
        elif target_ext == "flac":
            cmd += ["-vn", "-c:a", "flac"]
        elif target_ext in ("m4a", "aac"):
            cmd += ["-vn", "-c:a", "aac", "-b:a", ab or "256k"]
        elif target_ext == "ogg":
            cmd += ["-vn", "-c:a", "libvorbis"]
            if ab:
                cmd += ["-b:a", ab]
            else:
                cmd += ["-q:a", "6"]
        elif target_ext == "opus":
            cmd += ["-vn", "-c:a", "libopus", "-b:a", ab or "160k"]
        elif target_ext == "aiff":
            cmd += ["-vn", "-c:a", "pcm_s16be"]
            
        # Video conversion
        elif target_ext == "mp4":
            # Apple Silicon hardware acceleration if available, fallback to libx264
            cmd += ["-c:v", "h264_videotoolbox", "-b:v", "5000k", "-c:a", "aac", "-b:a", ab or "192k", "-movflags", "+faststart"]
        elif target_ext == "webm":
            cmd += ["-c:v", "libvpx-vp9", "-crf", "30", "-b:v", "0", "-c:a", "libopus", "-b:a", ab or "128k"]
        elif target_ext == "mov":
            cmd += ["-c:v", "h264_videotoolbox", "-b:v", "6000k", "-c:a", "aac", "-b:a", ab or "256k"]
        elif target_ext == "mkv":
            cmd += ["-c:v", "h264_videotoolbox", "-b:v", "5000k", "-c:a", "aac", "-b:a", ab or "192k"]
        elif target_ext == "avi":
            cmd += ["-c:v", "mpeg4", "-q:v", "3", "-c:a", "mp3", "-b:a", ab or "192k"]
        elif target_ext == "gif":
            # High quality 2-pass palette generator for silky smooth GIFs
            cmd += [
                "-vf", "fps=15,scale=480:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse",
                "-loop", "0"
            ]
            
        cmd += ["-progress", "pipe:1", str(self.output_path)]
        
        self.process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1
        )

        rc = self._pump_ffmpeg_progress()

        if rc != 0 and self.status != "cancelled":
            stderr_out = self.process.stderr.read()
            # If videotoolbox failed, retry with software libx264
            if "h264_videotoolbox" in cmd:
                self._run_ffmpeg_software_fallback(target_ext)
            else:
                raise RuntimeError(f"FFmpeg failed with code {rc}: {stderr_out[-300:]}")

    def _pump_ffmpeg_progress(self) -> int:
        """Read ffmpeg's -progress output until EOF, updating job progress
        from the actual encode position. Returns the process exit code."""
        started = time.time()
        for line in iter(self.process.stdout.readline, ''):
            if not line:
                break
            line = line.strip()
            if "=" in line:
                key, val = line.split("=", 1)
                val = val.strip()
                if key in ("out_time_us", "out_time_ms"):
                    # Both keys carry microseconds (out_time_ms is a legacy
                    # misnomer kept by some ffmpeg builds).
                    try:
                        time_us = int(val)
                        if self.total_duration and self.total_duration > 0:
                            p = (time_us / 1_000_000) / self.total_duration * 100.0
                            self._bump_progress(p)
                        else:
                            # Duration unknown (ffprobe failed): ease toward
                            # 90 while frames keep flowing; completion is
                            # still only reported by run().
                            elapsed = time.time() - started
                            self._bump_progress(90.0 * (1.0 - math.exp(-elapsed / 20.0)))
                    except ValueError:
                        pass
                elif key == "out_time":
                    self.time_encoded = val.split(".")[0]
                elif key == "speed":
                    self.speed = val
                elif key == "fps":
                    try:
                        self.fps = float(val)
                    except ValueError:
                        pass
                elif key == "bitrate":
                    self.bitrate = val
                elif key == "progress" and val == "end" and self.status != "cancelled":
                    self.progress = 100.0
            self.updated_at = time.time()

        self.process.stdout.close()
        return self.process.wait()

    def _run_ffmpeg_software_fallback(self, target_ext: str):
        cmd = ["ffmpeg", "-y", "-hide_banner", "-nostats", "-i", str(self.input_path)]
        if target_ext == "mp4":
            cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "22", "-c:a", "aac", "-b:a", "192k"]
        elif target_ext == "mov":
            cmd += ["-c:v", "libx264", "-c:a", "aac"]
        cmd += ["-progress", "pipe:1", str(self.output_path)]
        
        self.process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        # Parse progress here too — previously this loop drained stdout
        # without reading it, so the bar froze for the whole fallback encode.
        rc = self._pump_ffmpeg_progress()
        if rc != 0:
            raise RuntimeError("FFmpeg software fallback conversion failed.")

    def apply_crop_to_content(self, img, tolerance: int = 15):
        """
        Crop empty space and uniform borders around image content.
        Handles both transparent margins (alpha channel) and uniform/near-uniform
        background borders (e.g. solid white, black, or edge color).
        """
        from PIL import Image, ImageChops

        orig_mode = img.mode
        if orig_mode == "P":
            img = img.convert("RGBA")

        # 1. Trim transparent borders if alpha exists
        if "A" in img.getbands():
            alpha = img.getchannel("A")
            alpha_mask = alpha.point(lambda p: 255 if p > 10 else 0)
            bbox = alpha_mask.getbbox()
            if bbox and bbox != (0, 0, img.width, img.height):
                img = img.crop(bbox)

        # 2. Trim uniform / near-uniform color borders
        rgb = img.convert("RGB")
        w, h = rgb.size
        if w <= 4 or h <= 4:
            return img

        corners = [
            rgb.getpixel((0, 0)),
            rgb.getpixel((w - 1, 0)),
            rgb.getpixel((0, h - 1)),
            rgb.getpixel((w - 1, h - 1)),
        ]

        candidates = []
        for c in corners + [(255, 255, 255), (0, 0, 0)]:
            if not any(sum(abs(c[i] - ex[i]) for i in range(3)) < 10 for ex in candidates):
                candidates.append(c)

        best_bbox = None
        min_area = w * h

        for bg_color in candidates:
            bg = Image.new("RGB", (w, h), bg_color)
            diff = ImageChops.difference(rgb, bg)
            diff_gray = diff.convert("L")
            mask = diff_gray.point(lambda p: 255 if p > tolerance else 0)
            bbox = mask.getbbox()
            if bbox:
                bw = bbox[2] - bbox[0]
                bh = bbox[3] - bbox[1]
                area = bw * bh
                if (bbox[0] > 0 or bbox[1] > 0 or bbox[2] < w or bbox[3] < h) and area < min_area:
                    matching_corners = sum(
                        1 for c in corners if sum(abs(c[i] - bg_color[i]) for i in range(3)) <= tolerance * 3
                    )
                    if matching_corners >= 2 or bg_color == corners[0]:
                        min_area = area
                        best_bbox = bbox

        if best_bbox:
            img = img.crop(best_bbox)

        return img

    def apply_rounded_corners(self, img, radius_ratio: float = 0.5):
        """Apply smooth anti-aliased 50% rounded corners to image"""
        from PIL import Image, ImageDraw, ImageChops
        w, h = img.size
        radius = int(min(w, h) * (radius_ratio / 2.0))
        if radius <= 0:
            return img
        scale = 2
        mask = Image.new('L', (w * scale, h * scale), 0)
        draw = ImageDraw.Draw(mask)
        draw.rounded_rectangle([(0, 0), (w * scale - 1, h * scale - 1)], radius=radius * scale, fill=255)
        mask = mask.resize((w, h), Image.Resampling.LANCZOS)
        
        rgba = img.convert('RGBA')
        if 'A' in img.getbands():
            orig_a = img.getchannel('A')
            mask = ImageChops.multiply(orig_a, mask)
        rgba.putalpha(mask)
        return rgba

    def _save_pillow_image(self, img, target_ext: str):
        from PIL import Image
        fmt_map = {
            "jpg": "JPEG",
            "jpeg": "JPEG",
            "png": "PNG",
            "webp": "WEBP",
            "gif": "GIF",
            "bmp": "BMP",
            "tiff": "TIFF",
            "ico": "ICO",
            "pdf": "PDF",
            "avif": "AVIF",
        }
        fmt = fmt_map.get(target_ext, target_ext.upper())

        # Handling Alpha / Transparency for JPEG/BMP/PDF
        if target_ext in ("jpg", "jpeg", "bmp", "pdf") and img.mode in ("RGBA", "LA", "P"):
            background = Image.new("RGB", img.size, (255, 255, 255))
            if img.mode == "P":
                img = img.convert("RGBA")
            background.paste(img, mask=img.split()[-1])
            img = background
        elif target_ext not in ("jpg", "jpeg", "bmp", "pdf") and img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGBA")

        if fmt == "ICO":
            img.save(self.output_path, format=fmt, sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
        elif fmt == "JPEG":
            img.save(self.output_path, format=fmt, quality=95, optimize=True)
        elif fmt == "WEBP":
            img.save(self.output_path, format=fmt, quality=95)
        elif fmt == "PNG":
            img.save(self.output_path, format=fmt, optimize=True)
        else:
            try:
                img.save(self.output_path, format=fmt)
            except Exception:
                cmd = ["sips", "-s", "format", target_ext, str(self.input_path), "--out", str(self.output_path)]
                subprocess.run(cmd, check=True)

    def _run_image_conversion(self, input_ext: str, target_ext: str):
        self.speed = "Instant"
        from PIL import Image, ImageOps

        # Special format: PDF to images via pdftoppm
        if input_ext == "pdf" and target_ext in ("png", "jpg", "jpeg"):
            fmt = "-png" if target_ext == "png" else "-jpeg"
            stem = self.output_path.stem
            out_prefix = str(OUTPUT_DIR / f"{self.job_id}_{stem}")
            page_total = None
            try:
                info = subprocess.run(["pdfinfo", str(self.input_path)],
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
                for ln in info.stdout.splitlines():
                    if ln.startswith("Pages:"):
                        page_total = int(ln.split(":", 1)[1].strip())
            except Exception:
                page_total = None
            proc = subprocess.Popen(["pdftoppm", fmt, "-r", "150", str(self.input_path), out_prefix],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            # Real progress: count pages as pdftoppm writes them
            t0 = time.time()
            while proc.poll() is None:
                if self.status == "cancelled":
                    proc.terminate()
                    break
                done_pages = len(list(OUTPUT_DIR.glob(f"{self.job_id}_{stem}*.{target_ext}")))
                if page_total:
                    self._bump_progress(5.0 + 60.0 * min(done_pages / page_total, 1.0))
                else:
                    self._bump_progress(5.0 + 60.0 * (1.0 - math.exp(-(time.time() - t0) / 3.0)))
                time.sleep(0.2)
            if proc.returncode not in (0, None) and self.status != "cancelled":
                raise RuntimeError("pdftoppm failed to render PDF pages")
            self._bump_progress(65.0)
            generated = sorted(list(OUTPUT_DIR.glob(f"{self.job_id}_{stem}*.{target_ext}")))
            if generated:
                if self.crop_to_content:
                    for idx, f in enumerate(generated):
                        pimg = Image.open(f)
                        pimg = self.apply_crop_to_content(pimg)
                        pimg.save(f)
                        self._bump_progress(65.0 + 27.0 * (idx + 1) / len(generated))
                if len(generated) == 1:
                    generated[0].rename(self.output_path)
                else:
                    import zipfile
                    zip_path = self.output_path.with_suffix(".zip")
                    with zipfile.ZipFile(zip_path, 'w') as zf:
                        for f in generated:
                            zf.write(f, f.name)
                            f.unlink()
                    self.output_path = zip_path
                    self.output_filename = f"{stem}_pages.zip"
            self._bump_progress(97.0)
            return

        # Fast-path: SVG to PNG/PDF via rsvg-convert when no image filters are requested
        has_filters = self.remove_background or self.crop_to_content or self.rounded_corners
        if input_ext == "svg" and not has_filters:
            if shutil.which("rsvg-convert"):
                self._bump_progress(30.0)
                format_flag = "pdf" if target_ext == "pdf" else "png"
                cmd = ["rsvg-convert", "-f", format_flag, "-o", str(self.output_path), str(self.input_path)]
                subprocess.run(cmd, check=True)
                if target_ext not in ("png", "pdf"):
                    im = Image.open(self.output_path)
                    self._save_pillow_image(im, target_ext)
                self._bump_progress(97.0)
                return

        # Fast-path: Vectorize raster directly to SVG when no image filters are requested
        if target_ext == "svg" and not has_filters:
            import vtracer

            def _vectorize():
                try:
                    vtracer.convert_image_to_svg_py(str(self.input_path), str(self.output_path))
                except Exception:
                    temp_png = OUTPUT_DIR / f"{self.job_id}_temp.png"
                    img0 = Image.open(self.input_path)
                    img0.save(temp_png, format="PNG")
                    vtracer.convert_image_to_svg_py(str(temp_png), str(self.output_path))
                    if temp_png.exists():
                        temp_png.unlink()

            self._run_blocking_with_creep(_vectorize, 5.0, 97.0, tau=2.0)
            return

        # General pipeline: build weighted progress bands (0 -> 97) for the
        # steps this job actually runs, so the bar advances at every real
        # stage and creeps gradually through the long blocking ones.
        steps = [("load", 1.0)]
        if self.remove_background:
            steps.append(("rembg", 6.0))
        if self.crop_to_content:
            steps.append(("crop", 1.5))
        if self.rounded_corners:
            steps.append(("rounded", 1.0))
        steps.append(("save", 2.0))
        total_w = sum(w for _, w in steps)
        bands: Dict[str, Any] = {}
        acc = 0.0
        for name, w in steps:
            bands[name] = (97.0 * acc / total_w, 97.0 * (acc + w) / total_w)
            acc += w

        # Load / rasterize input
        if input_ext == "svg":
            temp_svg_png = OUTPUT_DIR / f"{self.job_id}_svg_in.png"
            if shutil.which("rsvg-convert"):
                cmd = ["rsvg-convert", "-f", "png", "-o", str(temp_svg_png), str(self.input_path)]
                subprocess.run(cmd, check=True)
                img = Image.open(temp_svg_png)
            else:
                img = Image.open(self.input_path)
        else:
            img = Image.open(self.input_path)
            img = ImageOps.exif_transpose(img)
        self._bump_progress(bands["load"][1])

        # 1. Background removal if requested (one long blocking AI call —
        # creep across its band while inference runs)
        if self.remove_background:
            self.speed = "AI Cutout"
            import rembg
            s, e = bands["rembg"]
            img = self._run_blocking_with_creep(lambda: rembg.remove(img), s, e, tau=6.0)

        # 2. Crop to content (empty borders / margins / whitespace)
        if self.crop_to_content:
            self.speed = "Autocropping"
            img = self.apply_crop_to_content(img)
            self._bump_progress(bands["crop"][1])

        # 3. Rounded corners (50% capsule/pill curve)
        if self.rounded_corners:
            self.speed = "Rounding Corners"
            img = self.apply_rounded_corners(img, 0.5)
            self._bump_progress(bands["rounded"][1])

        # 4. Save output
        self.speed = "Saving"
        s, e = bands["save"]
        if target_ext == "svg":
            import vtracer

            def _save_svg():
                temp_png = OUTPUT_DIR / f"{self.job_id}_out.png"
                img.save(temp_png, format="PNG")
                vtracer.convert_image_to_svg_py(str(temp_png), str(self.output_path))
                if temp_png.exists():
                    temp_png.unlink()

            self._run_blocking_with_creep(_save_svg, s, e, tau=2.0)
        else:
            self._run_blocking_with_creep(lambda: self._save_pillow_image(img, target_ext), s, e, tau=1.5)

    def _run_doc_conversion(self, input_ext: str, target_ext: str):
        self.speed = "Processing"

        if target_ext == "pdf":
            # Markdown/HTML/DOCX to PDF via pandoc to HTML then headless Chrome to PDF
            html_temp = OUTPUT_DIR / f"{self.job_id}_temp.html"
            cmd_pandoc = ["pandoc", str(self.input_path), "-s", "--metadata", "title=Document", "-o", str(html_temp)]
            self._run_subprocess_with_creep(cmd_pandoc, 5.0, 45.0, tau=1.0)

            # Chrome print-to-pdf
            chrome_app = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
            if Path(chrome_app).exists():
                cmd_chrome = [
                    chrome_app,
                    "--headless",
                    "--disable-gpu",
                    f"--print-to-pdf={self.output_path}",
                    str(html_temp)
                ]
                self._run_subprocess_with_creep(cmd_chrome, 45.0, 97.0, tau=2.0)
                if html_temp.exists():
                    html_temp.unlink()
            else:
                # If no Chrome, rename html as fallback
                self.output_path = html_temp
                self.output_filename = f"{Path(self.original_filename).stem}.html"
        else:
            cmd = ["pandoc", str(self.input_path), "-o", str(self.output_path)]
            self._run_subprocess_with_creep(cmd, 5.0, 97.0, tau=1.5)
