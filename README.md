# local-file-converter

Private backup of the Local File Converter app on the Mac
(`~/offline-file-converter`). A fully offline file-conversion tool with
a local web UI — nothing leaves the machine.

## Files

- `converter.py` — the conversion engine
- `server.py` — the local web service (port 8091)
- `launch.py` — the launcher (starts the service, opens the page)
- `Local File Converter.command` — the double-click launcher
- `static/index.html` — the web UI
- `scripts/` — helper scripts (vision labels, portfolio stats sync)

## NOT in this repo (by design)

- `venv/`, `__pycache__/` — Python environments and caches.
- `outputs/`, `uploads/`, `conversion-history.jsonl` — converted files
  and runtime history; they live only on the Mac.
- `Local File Converter.app`, `app_icon.icns`, favicon/icon images —
  binary artifacts (the snapshot push is text-only).
- `*.bak-*`, `*.before-*` — dated backup copies of the code files.

## Audit note

All files were scanned for embedded credentials before pushing
(Dec 5, 2026): none found — the app is fully offline and uses no API
keys or tokens. The live folder on the Mac remains the source of truth;
this repo is a safety copy, not a deploy source.
