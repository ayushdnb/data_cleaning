# scripts/04_safety_skim.py
# ------------------------------------------------------------
# Leakage/PII scrubber for literary corpora (fast, loud, parallel).
# - Redacts emails, phones, cc-like numbers, keys/tokens, long hex/base64
# - Flags high-entropy windows (likely dumps/keys) and redacts
# - Strips <script>/<style> blocks and generic HTML tags (keeps inner text)
# - Returns cleaned text + detailed stats
#
# CLI:
#   python scripts\04_safety_skim.py --in "raw_data\**\*.txt" --out_dir cleaned_data --jobs -1 --verbose
#   python scripts\04_safety_skim.py --in raw_data\gutenberg --dry --verbose
#   python scripts\04_safety_skim.py --in some.txt --out out.txt
#
# Notes:
# - CPU-bound; use --jobs to saturate cores. GPU irrelevant.
# - Reads file fully (safe for typical corpus files). If you expect many 50MB+ files,
#   reduce --jobs to keep RAM stable.
# ------------------------------------------------------------

from __future__ import annotations
from pathlib import Path
import argparse, glob, math, os, time
import regex as re
from typing import Dict, Any, Tuple, List, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed

# ---------- Emojis ----------
E = {
    "hdr": "🛡️",
    "scan": "🔎",
    "ok": "✅",
    "drop": "🗑️",
    "warn": "⚠️",
    "err": "🛑",
    "step": "⚙️",
    "sum": "📊",
    "tele": "🧭",
}

# ---------- Optional telemetry ----------
try:
    import psutil
    _HAS_PSUTIL = True
except Exception:
    _HAS_PSUTIL = False

def _telemetry() -> str:
    if not _HAS_PSUTIL:
        return ""
    try:
        p = psutil.Process()
        rss = p.memory_info().rss / (1024**2)
        cpu = psutil.cpu_percent(interval=None)
        return f"{E['tele']} CPU {cpu:>4.1f}% | RSS {rss:>6.1f} MB"
    except Exception:
        return ""

# ---------- Patterns ----------
RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# Permissive but guarded phone pattern (grouped digits, avoids dates)
RE_PHONE = re.compile(r"(?:\+?\d{1,3}[\s.\-\)]*)?(?:\(?\d{2,4}\)?[\s.\-]*)\d{3,4}[\s.\-]*\d{4}\b")
# Tokens/keys/passwords nearby
RE_KEYVAL = re.compile(r"(?:secret|token|api[_-]?key|password|passwd|auth[_-]?token)\s*[:=]\s*[A-Za-z0-9_\-./+=]{12,}", re.I)
# Long hex & base64 runs
RE_HEX = re.compile(r"\b(?:[A-Fa-f0-9]{2}){16,}\b")  # ≥32 hex chars
RE_B64 = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{40,}={0,2}(?![A-Za-z0-9+/=])")
# CC/gov-id-ish numbers (13–19 digits with optional separators)
RE_CCISH = re.compile(r"\b(?:\d[ -]?){13,19}\b")
# HTML/script/style
RE_SCRIPT = re.compile(r"(?is)<script[^>]*>.*?</script>")
RE_STYLE  = re.compile(r"(?is)<style[^>]*>.*?</style>")
RE_TAG    = re.compile(r"(?is)<[^>]+>")  # generic tags

# Whitespace cleanups
RE_TRAIL_WS = re.compile(r"[ \t]+\n")
RE_MANY_BLANKS = re.compile(r"\n{3,}")

def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    freq = {}
    for ch in s:
        freq[ch] = freq.get(ch, 0) + 1
    ent = 0.0
    n = len(s)
    for c in freq.values():
        p = c / n
        ent -= p * math.log2(p)
    return ent

def _tolerant_read(p: Path) -> str:
    # pipeline should pass normalized UTF-8, but be defensive here
    try:
        return p.read_text(encoding="utf-8")
    except Exception:
        return p.read_text(encoding="utf-8", errors="ignore")

def _write_text(p: Path, s: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(s, encoding="utf-8", newline="\n")

def redact(text: str, *, verbose: bool = False, label: str = "") -> tuple[str, dict]:
    """Main redaction routine. Returns (cleaned_text, stats)."""
    stats = {
        "html_stripped": 0,
        "redact_email": 0, "redact_phone": 0, "redact_keyval": 0,
        "redact_hex": 0, "redact_b64": 0, "redact_ccish": 0,
        "redact_entropy": 0,
    }

    # 1) Remove <script>/<style> completely
    t = time.time()
    before = len(text)
    text = RE_SCRIPT.sub("", text)
    text = RE_STYLE.sub("", text)
    if len(text) != before:
        stats["html_stripped"] += 1
    if verbose:
        print(f"{E['step']} [{label}] strip <script>/<style> +{time.time()-t:0.3f}s", flush=True)

    # 2) Strip remaining tags but keep inner text
    t = time.time()
    t2 = RE_TAG.sub("", text)
    if t2 != text:
        stats["html_stripped"] += 1
        text = t2
    if verbose:
        print(f"{E['step']} [{label}] strip generic HTML tags +{time.time()-t:0.3f}s", flush=True)

    # Helper for counting replacements
    def sub_and_count(pat, repl_tag):
        nonlocal text
        count = 0
        def _repl(_):
            nonlocal count
            count += 1
            return f"<REDACTED:{repl_tag}>"
        text = pat.sub(_repl, text)
        return count

    # 3) Direct patterns
    t = time.time()
    stats["redact_email"]  += sub_and_count(RE_EMAIL,  "EMAIL")
    stats["redact_phone"]  += sub_and_count(RE_PHONE,  "PHONE")
    stats["redact_keyval"] += sub_and_count(RE_KEYVAL, "KEY")
    stats["redact_hex"]    += sub_and_count(RE_HEX,    "HEX")
    stats["redact_b64"]    += sub_and_count(RE_B64,    "B64")
    stats["redact_ccish"]  += sub_and_count(RE_CCISH,  "CCISH")
    if verbose:
        print(f"{E['step']} [{label}] direct regex redactions +{time.time()-t:0.3f}s", flush=True)

    # 4) Entropy windows (line-based to avoid nuking poetry/normal prose)
    #    window=96, step=96; redact if high-entropy *and* looks like hex or b64 in that window.
    t = time.time()
    out_lines = []
    for ln in text.splitlines():
        if len(ln) >= 128:
            buf = list(ln)
            window = 96
            step = 96
            i = 0
            changed = False
            while i + window <= len(buf):
                w = "".join(buf[i:i+window])
                if (shannon_entropy(w) >= 4.5) and (RE_B64.search(w) or RE_HEX.search(w)):
                    buf[i:i+window] = list("<REDACTED:ENTROPY>")
                    stats["redact_entropy"] += 1
                    changed = True
                    i += window
                else:
                    i += step
            if changed:
                ln = "".join(buf)
        out_lines.append(ln)
    text = "\n".join(out_lines)
    if verbose:
        print(f"{E['step']} [{label}] entropy windows +{time.time()-t:0.3f}s", flush=True)

    # 5) Whitespace tidy
    t = time.time()
    text = RE_TRAIL_WS.sub("\n", text)
    text = RE_MANY_BLANKS.sub("\n\n", text)
    if not text.endswith("\n"):
        text += "\n"
    if verbose:
        print(f"{E['step']} [{label}] whitespace normalize +{time.time()-t:0.3f}s", flush=True)

    return text, stats

# ---------- Worker ----------
def _process_one(
    in_path: str,
    out_path: Optional[str],
    dry: bool,
    verbose: bool,
) -> Tuple[str, Dict[str, Any], Optional[str]]:
    """
    Process a single file. Returns (path, stats, error_message_or_None).
    """
    p = Path(in_path)
    try:
        raw = _tolerant_read(p)
        cleaned, stats = redact(raw, verbose=verbose, label=p.name if verbose else "")
        if not dry and out_path:
            _write_text(Path(out_path), cleaned)
        return (in_path, stats, None)
    except Exception as e:
        return (in_path, {}, f"{type(e).__name__}: {e}")

# ---------- Path expansion & mapping ----------
def _expand_paths(inp: str) -> List[Path]:
    p = Path(inp)
    if p.is_file():
        return [p]
    if p.is_dir():
        return list(p.rglob("*.txt"))
    return [Path(x) for x in glob.glob(inp, recursive=True)]

def _map_out_path(in_root: Path, fp: Path, out_dir: Path) -> Path:
    try:
        rel = fp.relative_to(in_root)
    except Exception:
        # if pattern/glob: best-effort – keep filename under out_dir/flat
        rel = fp.name
    return out_dir / rel

# ---------- CLI ----------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Safety skim to redact PII/keys/dumps and strip HTML."
    )
    ap.add_argument("--in", dest="inp", required=True, help="Path to .txt | directory | glob (supports **)")
    ap.add_argument("--out", dest="out_file", help="Single output path (only when input is a single file)")
    ap.add_argument("--out_dir", type=str, default="", help="Output directory mirroring input tree for multi-file runs")
    ap.add_argument("--jobs", type=int, default=1, help="Workers: N, or -1 for all CPUs")
    ap.add_argument("--print_every", type=int, default=50, help="Heartbeat every N files")
    ap.add_argument("--dry", action="store_true", help="Do not write outputs; just scan and report")
    ap.add_argument("--verbose", action="store_true", help="Excessive per-file step prints with emojis")
    args = ap.parse_args(argv)

    paths = _expand_paths(args.inp)
    if not paths:
        print(f"{E['err']} No files matched: {args.inp}")
        return 2

    # Output routing sanity
    out_dir = Path(args.out_dir) if args.out_dir else None
    single_in = (len(paths) == 1)
    if args.out_file and not single_in:
        print(f"{E['err']} --out is only valid for a single input file. Use --out_dir for batches.")
        return 2
    if out_dir and not args.dry:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Determine jobs
    if args.jobs in (-1, 0):
        jobs = max(1, (os.cpu_count() or 2))
    else:
        jobs = max(1, args.jobs)

    total = len(paths)
    redacted_files = 0
    t0 = time.time()

    print(f"{E['hdr']} Safety skim starting | files={total} | jobs={jobs} | out_dir={'-' if not out_dir else out_dir}")
    if args.verbose:
        print(_telemetry())

    # Precompute output paths for batch runs
    in_root = Path(args.inp) if Path(args.inp).is_dir() else (Path(args.inp).parent if single_in else Path.cwd())

    # Dispatch pool
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        futures = []
        for fp in paths:
            if args.out_file:
                out_path = args.out_file
            elif out_dir:
                out_p = _map_out_path(in_root, fp, out_dir)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_path = str(out_p)
            else:
                out_path = ""  # not writing (dry or preview mode)
            futures.append(ex.submit(_process_one, str(fp), out_path, args.dry, args.verbose))

        kept_stats: List[Tuple[str, Dict[str, Any]]] = []
        for i, fut in enumerate(as_completed(futures), 1):
            path, stats, err = fut.result()
            if err:
                print(f"{E['err']} {path} :: {err}")
            else:
                hits = sum(v for k, v in stats.items() if k.startswith("redact_"))
                if hits > 0:
                    redacted_files += 1
                if args.verbose:
                    print(f"{E['ok']} {path} | hits={hits}  {stats}")
                kept_stats.append((path, stats))

            # heartbeat
            if (i % max(1, args.print_every)) == 0 or i == total:
                elapsed = time.time() - t0
                rate = i / max(elapsed, 1e-6)
                eta = (total - i) / max(rate, 1e-6)
                print(f"{E['scan']} {i}/{total} processed | redactions_in={redacted_files} "
                      f"| {rate:0.2f} files/s | ETA~{eta/60:0.1f} min  {_telemetry()}")

    elapsed = time.time() - t0
    print(f"\n{E['sum']} scanned {total} files; redactions in {redacted_files} files | "
          f"elapsed {elapsed:0.1f}s | {total/max(elapsed,1e-6):0.2f} files/s")
    if args.dry:
        print(f"{E['warn']} dry-run: outputs not written.")

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
