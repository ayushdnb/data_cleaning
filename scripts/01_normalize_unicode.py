# scripts/01_normalize_unicode.py
# ------------------------------------------------------------
# Unicode + layout normalizer (fast, safe, optionally LOUD).
# - Tolerant decode (utf-8 → utf-8-sig → latin-1 fallback)
# - NFC compose + ftfy (mojibake fix) [can skip with --no-ftfy or env]
# - Curly quotes/dashes/ellipsis → ASCII via translate()
# - Strip control/BiDi except \n and \t
# - Normalize CR/LF to \n, collapse >2 blank lines to exactly 2
# - Trim trailing spaces/tabs before newline; keep indentation
# - Ensures one trailing newline
#
# Programmatic:
#   normalize_text(raw_bytes, *, return_stats=False, verbose=False, label=None,
#                  step_index=None, step_total=None)
#
# Env toggles:
#   NORM_VERBOSE=1      -> force verbose prints
#   NORM_SKIP_FTFY=1    -> skip ftfy (speed)
#   NORM_SKIP_PUNCT=1   -> skip punctuation mapping
# ------------------------------------------------------------

from __future__ import annotations
import argparse
import os
import time
import unicodedata
from typing import Tuple, Dict, Any
import regex as re

try:
    from ftfy import fix_text
    _HAS_FTFY = True
except Exception:
    _HAS_FTFY = False

try:
    import psutil  # optional: CPU/RAM telemetry in verbose mode
    _HAS_PSUTIL = True
except Exception:
    _HAS_PSUTIL = False

# ---------- punctuation map via translate() ----------
_PUNCT_TRANS = str.maketrans({
    "\u2018": "'",  # ‘
    "\u2019": "'",  # ’
    "\u201C": '"',  # “
    "\u201D": '"',  # ”
    "\u2013": "-",  # –
    "\u2014": "-",  # —
    "\u2026": "...",  # …
})

CTRL_WHITELIST = {"\n", "\t"}

# ---------- precompiled regex ----------
RE_MANY_BLANKS = re.compile(r"\n{3,}")
RE_TRAIL_WS = re.compile(r"[ \t]+\n")

# ---------- pretty logging ----------
_EMOJI = {
    "hdr": "🗜️",
    "decode": "🔓",
    "nfc": "🧩",
    "ftfy": "🧼",
    "punct": "🔤",
    "controls": "🧹",
    "layout": "📐",
    "done": "✅",
    "warn": "⚠️",
}

def _telemetry() -> str:
    if not _HAS_PSUTIL:
        return ""
    try:
        p = psutil.Process()
        rss = p.memory_info().rss / (1024**2)
        cpu = psutil.cpu_percent(interval=None)
        return f" | CPU {cpu:>4.1f}% | RSS {rss:>6.1f} MB"
    except Exception:
        return ""

def _vprint(enabled: bool, msg: str) -> None:
    if enabled:
        print(msg + _telemetry(), flush=True)

# ---------- helpers ----------
def tolerant_decode(raw: bytes) -> str:
    """Decode with utf-8, then utf-8-sig, then latin-1; ignore errors last."""
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="ignore")

def strip_controls(text: str) -> str:
    """Remove control and BiDi chars, except newline and tab."""
    out = []
    a = out.append
    for ch in text:
        if unicodedata.category(ch).startswith("C") and ch not in CTRL_WHITELIST:
            continue
        a(ch)
    return "".join(out)

def _looks_ascii_fast(s: str) -> bool:
    try:
        s.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False

# ---------- core ----------
def normalize_text(
    raw_bytes: bytes,
    *,
    return_stats: bool = False,
    verbose: bool = False,
    label: str | None = None,
    step_index: int | None = None,
    step_total: int | None = None,
):
    """
    Normalize raw text bytes to clean UTF-8, preserving literary structure.
    Returns:
      - str when return_stats=False
      - (str, dict) when return_stats=True
    """
    loud = bool(verbose or os.environ.get("NORM_VERBOSE") == "1")
    skip_ftfy = bool(os.environ.get("NORM_SKIP_FTFY") == "1")
    skip_punct = bool(os.environ.get("NORM_SKIP_PUNCT") == "1")

    step_tag = ""
    if label:
        if step_index is not None and step_total is not None:
            step_tag = f"[NORM {step_index}/{step_total}] {label}"
        else:
            step_tag = f"[NORM] {label}"

    t0 = time.time()
    _vprint(loud, f"{_EMOJI['hdr']} {step_tag} starting")

    # 1) tolerant decode
    t = time.time()
    txt0 = tolerant_decode(raw_bytes)
    crlf0 = txt0.count("\r\n")
    cr0 = txt0.count("\r") - crlf0
    trailing_ws0 = len(RE_TRAIL_WS.findall(txt0))
    _vprint(loud, f"{_EMOJI['decode']} decode ok (CRLF={crlf0}, CR={cr0}, trailWS={trailing_ws0})  +{time.time()-t:0.3f}s")

    # Early ASCII fast-path (just normalize newlines and ensure trailing \n)
    # Useful for tiny/clean files; still apply minimal cleanup.
    if _looks_ascii_fast(txt0):
        t = time.time()
        txt = txt0.replace("\r\n", "\n").replace("\r", "\n")
        blanks_before = len(RE_MANY_BLANKS.findall(txt))
        txt = RE_MANY_BLANKS.sub("\n\n", txt)
        trimmed = len(RE_TRAIL_WS.findall(txt))
        txt = RE_TRAIL_WS.sub("\n", txt)
        if not txt.endswith("\n"):
            txt += "\n"
        _vprint(loud, f"{_EMOJI['layout']} ASCII fast-path (collapsed={blanks_before}, trimWS={trimmed}) +{time.time()-t:0.3f}s")
        total = time.time() - t0
        _vprint(loud, f"{_EMOJI['done']} done in {total:0.3f}s (ASCII fast-path)")
        if not return_stats:
            return txt
        stats = {
            "crlf_to_lf": crlf0,
            "cr_to_lf": cr0,
            "collapsed_blank_runs": blanks_before,
            "trimmed_trailing_ws": trimmed,
            "elapsed_sec": round(total, 3),
            "fast_path": True,
        }
        return txt, stats

    # 2) Unicode NFC
    t = time.time()
    txt = unicodedata.normalize("NFC", txt0)
    _vprint(loud, f"{_EMOJI['nfc']} NFC normalize                                 +{time.time()-t:0.3f}s")

    # 3) ftfy (mojibake fix)
    if not skip_ftfy:
        if _HAS_FTFY:
            t = time.time()
            txt = fix_text(txt, normalization="NFC")
            _vprint(loud, f"{_EMOJI['ftfy']} ftfy fix                                      +{time.time()-t:0.3f}s")
        else:
            _vprint(loud, f"{_EMOJI['warn']} ftfy not installed; skipping")
    else:
        _vprint(loud, f"{_EMOJI['ftfy']} ftfy skipped by user/env")

    # 4) punctuation mapping
    if not skip_punct:
        t = time.time()
        txt = txt.translate(_PUNCT_TRANS)
        _vprint(loud, f"{_EMOJI['punct']} punctuation map → ASCII                      +{time.time()-t:0.3f}s")
    else:
        _vprint(loud, f"{_EMOJI['punct']} punctuation map skipped by user/env")

    # 5) strip controls
    t = time.time()
    txt = strip_controls(txt)
    _vprint(loud, f"{_EMOJI['controls']} strip controls/BiDi (keep \\n,\\t)            +{time.time()-t:0.3f}s")

    # 6) line/space normalize
    t = time.time()
    txt = txt.replace("\r\n", "\n").replace("\r", "\n")
    blanks_before = len(RE_MANY_BLANKS.findall(txt))
    txt = RE_MANY_BLANKS.sub("\n\n", txt)
    trimmed = len(RE_TRAIL_WS.findall(txt))
    txt = RE_TRAIL_WS.sub("\n", txt)
    if not txt.endswith("\n"):
        txt += "\n"
    _vprint(loud, f"{_EMOJI['layout']} line/space normalize (collapsed={blanks_before}, trimWS={trimmed}) +{time.time()-t:0.3f}s")

    total = time.time() - t0
    _vprint(loud, f"{_EMOJI['done']} done in {total:0.3f}s")

    if not return_stats:
        return txt
    stats: Dict[str, Any] = {
        "crlf_to_lf": crlf0,
        "cr_to_lf": cr0,
        "collapsed_blank_runs": blanks_before,
        "trimmed_trailing_ws": trimmed,
        "elapsed_sec": round(total, 3),
        "fast_path": False,
    }
    return txt, stats

# ------------------------- CLI -----------------------------
def _read_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()

def _write_text(path: str, text: str) -> None:
    # newline="\n" ensures LF on Windows
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)

def preview(text: str, width: int = 120, lines: int = 12) -> str:
    snippet = "\n".join(text.splitlines()[:lines])
    if len(snippet) > width * lines:
        snippet = snippet[: width * lines] + " …"
    return snippet

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Normalize a literary .txt file (Unicode + layout). "
                    "Default prints a preview; use --out to write full file."
    )
    ap.add_argument("--in", dest="inp", required=True, help="Path to raw input .txt")
    ap.add_argument("--out", dest="out", help="Optional path to write normalized text")
    ap.add_argument("--preview_lines", type=int, default=12, help="Preview lines when not writing")
    ap.add_argument("--verbose", action="store_true", help="Excessive step/timing prints with emojis")
    ap.add_argument("--no-ftfy", action="store_true", help="Skip ftfy even if installed")
    ap.add_argument("--no-punct", action="store_true", help="Skip punctuation mapping")
    args = ap.parse_args(argv)

    if args.no_ftfy:
        os.environ["NORM_SKIP_FTFY"] = "1"
    if args.no_punct:
        os.environ["NORM_SKIP_PUNCT"] = "1"

    raw = _read_bytes(args.inp)
    norm, stats = normalize_text(raw, return_stats=True, verbose=args.verbose, label=args.inp)

    if args.out:
        _write_text(args.out, norm)
        print(f"{_EMOJI['done']} Normalized → {args.out} (utf-8, NFC, cleaned)  stats={stats}")
    else:
        print("----- PREVIEW (normalized) -----")
        print(preview(norm, lines=args.preview_lines))
        print("----- END PREVIEW -----")
        print(f"[STATS] {stats}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
