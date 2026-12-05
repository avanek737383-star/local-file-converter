#!/usr/bin/env python3
import os
import sys
import atexit
import signal
import socket
import qrcode
import shutil
import subprocess
import json
from urllib.request import build_opener, ProxyHandler, HTTPSHandler
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

def mkcert_files():
    """The shared mkcert pair the AI Tutor uses (~/.mkcert/localhost.pem
    + localhost-key.pem; SANs: localhost / 127.0.0.1 / ::1). Returns
    (cert, key) Paths when both exist, else None — callers fall back
    to plain HTTP, the same if-present pattern as the Tutor."""
    cert = Path.home() / ".mkcert" / "localhost.pem"
    key = Path.home() / ".mkcert" / "localhost-key.pem"
    if cert.exists() and key.exists():
        return cert, key
    return None

def converter_is_running(port):
    # With the mkcert pair present the backend speaks HTTPS, but an
    # instance started before the TLS change still speaks plain HTTP —
    # probe HTTPS first (self-signed local CA, so unverified here),
    # then HTTP.
    import ssl
    openers = []
    try:
        openers.append(("https", build_opener(
            ProxyHandler({}),
            HTTPSHandler(context=ssl._create_unverified_context()),
        )))
    except Exception:
        pass
    openers.append(("http", build_opener(ProxyHandler({}))))
    for scheme, opener in openers:
        try:
            with opener.open(f"{scheme}://127.0.0.1:{port}/api/health", timeout=2) as response:
                if json.load(response) == {
                    "service": "offline-file-converter", "directory": str(BASE_DIR)
                }:
                    return True
        except Exception:
            continue
    return False

def open_converter(url):
    # Open as a TAB in Safari's current window, not a new window.
    # If Safari has no window open, a new window is created for the page.
    if os.path.exists("/Applications/Safari.app"):
        script = (
            "on run argv\n"
            "  set targetURL to item 1 of argv\n"
            "  tell application \"Safari\"\n"
            "    if (count of windows) > 0 then\n"
            "      tell front window\n"
            "        set current tab to (make new tab with properties {URL:targetURL})\n"
            "      end tell\n"
            "    else\n"
            "      make new document with properties {URL:targetURL}\n"
            "    end if\n"
            "    activate\n"
            "  end tell\n"
            "end run\n"
            )
        try:
            result = subprocess.run(
                ["/usr/bin/osascript", "-e", script, url],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
            )
            if result.returncode == 0:
                return
        except Exception:
            pass
    subprocess.Popen(["/usr/bin/open", url])

def start_reo_watcher(url, opener):
    """Keystroke watcher for the "reo" shortcut.

    Typing r-e-o (any case, NO Enter) in this terminal re-opens the
    service page in Safari. A daemon thread reads stdin one character
    at a time and keeps a rolling 3-character buffer; the moment it
    spells "reo" the opener runs again. The server (main thread) is
    not touched. On a real terminal the tty is put into cbreak mode
    with ECHO restored (so typed keys still show) and ISIG left on
    (so Ctrl+C keeps working through the normal signal handlers);
    the original tty state is restored at exit. Ctrl+D arrives as a
    plain byte in cbreak mode and simply clears any partial match.
    """
    import threading

    def _watch():
        fd = 0
        try:
            if sys.stdin.isatty():
                import termios
                import tty

                saved = termios.tcgetattr(fd)
                tty.setcbreak(fd)
                mode = termios.tcgetattr(fd)
                mode[3] |= termios.ECHO  # setcbreak clears ECHO; turn it back on
                termios.tcsetattr(fd, termios.TCSADRAIN, mode)
                atexit.register(
                    lambda: termios.tcsetattr(fd, termios.TCSADRAIN, saved)
                )
        except Exception:
            pass
        buf = ""
        try:
            while True:
                data = os.read(fd, 1)
                if not data:
                    break  # EOF — nothing left to watch
                ch = data.decode("utf-8", errors="ignore")
                if not ch:
                    continue
                if ch in ("\x03", "\x04"):
                    buf = ""
                    continue
                buf = (buf + ch)[-3:]
                if buf.lower() == "reo":
                    buf = ""
                    print("\n[reo] Re-opening the page in Safari…", flush=True)
                    try:
                        opener(url)
                    except Exception:
                        pass
        except OSError:
            pass

    threading.Thread(target=_watch, daemon=True).start()

def run_stats_sync():
    script = BASE_DIR / "scripts" / "sync-portfolio-stats.sh"
    if script.exists():
        print("[sync-stats] Checking portfolio stats for the File Converter\u2026")
        try:
            subprocess.Popen(["/bin/bash", str(script)])
        except Exception as e:
            print(f"[sync-stats] Could not start stats sync: {e}")

def describe_port_holder(port):
    """Best-effort name of the process listening on a TCP port."""
    try:
        res = subprocess.run(
            ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-F", "pc"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=5,
        )
        pid = cmd = None
        for line in res.stdout.splitlines():
            if line.startswith("p"):
                pid = line[1:]
            elif line.startswith("c"):
                cmd = line[1:]
        if pid:
            return f"{cmd or 'unknown process'} (PID {pid})"
    except Exception:
        pass
    return None

def find_tailscale_bin():
    """Locate the tailscale CLI (same candidate list the AI Tutor's
    launcher searches): Homebrew, /usr/local, the Tailscale app
    bundle, then PATH. The bare name is not always on PATH when the
    launcher runs outside a login shell."""
    for cand in (
        "/opt/homebrew/bin/tailscale",
        "/usr/local/bin/tailscale",
        "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
    ):
        if os.path.exists(cand) and os.access(cand, os.X_OK):
            return cand
    return shutil.which("tailscale")

def get_tailscale_info():
    ip = "127.0.0.1"
    hostname = socket.gethostname()
    ts = find_tailscale_bin()
    if not ts:
        return ip, hostname
    try:
        res = subprocess.run([ts, "ip", "-4"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0 and res.stdout.strip():
            ip = res.stdout.strip()
    except Exception:
        pass

    try:
        res = subprocess.run([ts, "status", "--json"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0:
            import json
            data = json.loads(res.stdout)
            dns = data.get("Self", {}).get("DNSName", "").rstrip(".")
            if dns:
                hostname = dns
    except Exception:
        pass

    return ip, hostname

def start_tailscale_serve(port=8091):
    """Ensure the tailnet-only HTTPS serve mapping for this port
    exists (the AI Tutor launcher pattern: check `serve status`
    first, add only if missing, never duplicate)."""
    ts = find_tailscale_bin()
    if not ts:
        return
    # Backend scheme mirrors the server itself: with the mkcert pair
    # present the backend is HTTPS, so serve targets it as
    # https+insecure (serve skips verifying the localhost cert — the
    # AI Tutor pattern); otherwise plain HTTP. An existing mapping
    # with the other scheme does not match the status check below,
    # so `serve --bg` re-asserts and corrects the target.
    if mkcert_files():
        target = f"https+insecure://127.0.0.1:{port}"
    else:
        target = f"http://127.0.0.1:{port}"
    try:
        res = subprocess.run(
            [ts, "serve", "status"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, timeout=10,
        )
        if res.returncode == 0 and f":{port}" in res.stdout and target in res.stdout:
            return  # mapping already present — nothing to change
        subprocess.run(
            [ts, "serve", "--bg", f"--https={port}", target],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False
        )
    except Exception:
        pass

def stop_tailscale_serve(port=8091):
    ts = find_tailscale_bin()
    if not ts:
        return
    try:
        subprocess.run(
            [ts, "serve", f"--https={port}", "off"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False
        )
    except Exception:
        pass

def print_banner(local_url, tailscale_https_url, direct_ip_url, qr_data):
    cyan = "\033[96m"
    green = "\033[92m"
    yellow = "\033[93m"
    bold = "\033[1m"
    dim = "\033[2m"
    reset = "\033[0m"

    print(f"\n{cyan}{bold}======================================================================{reset}")
    print(f"      {bold}🚀 LOCAL MEDIA & FILE CONVERTER (TAILNET ACTIVE){reset}")
    print(f"{cyan}{bold}======================================================================{reset}")
    print(f" • {bold}Hardware Acceleration:{reset} Apple Silicon VideoToolbox (H.264 / HEVC)")
    print(f" • {bold}Pause / Resume:{reset}        Full SIGSTOP/SIGCONT support (Lid-close safe)")
    print(f" • {bold}Limits:{reset}                No length or file size limits • 100% Offline")
    print(f"{cyan}----------------------------------------------------------------------{reset}")
    print(f" • {bold}Local URL:{reset}             {green}{local_url}{reset}")
    print(f" • {bold}Tailnet:{reset}               {green}{tailscale_https_url}{reset} (your devices only)")
    if direct_ip_url != tailscale_https_url:
        print(f" • {bold}Direct Tailscale IP:{reset}   {dim}{direct_ip_url}{reset}")
    print(f"{cyan}----------------------------------------------------------------------{reset}")
    print(f" {yellow}Scan from any phone/tablet on your Tailnet (HTTPS):{reset}\n")

    try:
        qr = qrcode.QRCode(border=1)
        qr.add_data(qr_data)
        qr.print_ascii(invert=True)
    except Exception:
        pass

    print(f"\n{dim}To stop: Press Ctrl+C in this window or close this tab.{reset}")
    print(f"{cyan}{bold}======================================================================{reset}\n")

def main():
    os.chdir(str(BASE_DIR))
    ts_ip, ts_host = get_tailscale_info()
    
    port = 8091
    tls = mkcert_files()
    local_url = f"{'https' if tls else 'http'}://localhost:{port}"

    if converter_is_running(port):
        print(f"Converter is already running. Opening {local_url}")
        run_stats_sync()
        open_converter(local_url)
        return

    # Reserve the local port before Tailscale opens its HTTPS listener.
    # A previous session's Tailscale serve entry for this very port can
    # survive a hard exit and keep the tailnet listener bound, which blocks
    # the local bind below (this was the Dec 2, 2026 "port unavailable"
    # failure on the old port). The serve slot belongs to this app, so clear
    # it first; it is recreated once the server is up.
    stop_tailscale_serve(port)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listener.bind(("0.0.0.0", port))
        listener.listen(128)
    except OSError as error:
        listener.close()
        print(f"Cannot start converter: port {port} is unavailable ({error}).")
        holder = describe_port_holder(port)
        if holder:
            print(f"Port {port} is currently held by: {holder}")
            print("Close that service and try again.")
        else:
            print("Close the other service using this port and try again.")
        return 1

    if "." in ts_host:
        tailscale_https_url = f"https://{ts_host}:{port}/"
    else:
        tailscale_https_url = f"http://{ts_ip}:{port}"
    direct_ip_url = f"http://{ts_ip}:{port}"

    # Start Tailscale HTTPS serve proxy
    start_tailscale_serve(port)

    # Register cleanup handlers to turn off Tailscale serve on exit
    cleaned = False
    def cleanup(*args):
        nonlocal cleaned
        if not cleaned:
            cleaned = True
            stop_tailscale_serve(port)
            listener.close()

    atexit.register(cleanup)
    signal.signal(signal.SIGINT, lambda s, f: (cleanup(), sys.exit(0)))
    signal.signal(signal.SIGTERM, lambda s, f: (cleanup(), sys.exit(0)))

    # Banner with QR code targeting the Tailscale HTTPS URL.
    print_banner(local_url, tailscale_https_url, direct_ip_url, tailscale_https_url)

    # Launch server
    import uvicorn
    from server import app
    class ConverterServer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            if self.started:
                open_converter(local_url)
                run_stats_sync()

    print("💡 Just type reo here anytime to re-open the page tab — no Enter needed.")
    start_reo_watcher(local_url, open_converter)
    try:
        ssl_kwargs = {}
        if tls:
            ssl_kwargs = {
                "ssl_certfile": str(tls[0]),
                "ssl_keyfile": str(tls[1]),
            }
        config = uvicorn.Config(app, host="0.0.0.0", port=port, log_level="warning", **ssl_kwargs)
        ConverterServer(config).run(sockets=[listener])
    finally:
        cleanup()

if __name__ == "__main__":
    sys.exit(main())
