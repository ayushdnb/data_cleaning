# scripts/synth_eval_tokens.py
# ------------------------------------------------------------
# Crude token estimator for planning (default: tokens ≈ words * MULT).
# - Streaming UTF-8 reads (O(1) memory) with robust word counting
# - Groups by filename prefix before first '_' (configurable)
# - Parallel over files/globs; heartbeat + ETA + telemetry
# - Optional JSON/CSV summaries
#
# Examples (Windows):
#   python scripts\synth_eval_tokens.py --synth_root raw_data\synthetic\text --jobs -1 --verbose
#   python scripts\synth_eval_tokens.py --in "raw_data\synthetic\text\**\*.txt" --mult 1.3 --group prefix --json_out reports\synth_tokens.json
#   python scripts\synth_eval_tokens.py --in raw_data\synthetic\text --csv_out reports\synth_tokens.csv --print_every 200
# ------------------------------------------------------------

from __future__ import annotations
import argparse, os, glob, time, csv, json
from pathlib import Path
from typing import Dict, Tuple, List, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed
import regex as re

# ---------- Emojis ----------
E = {
    "hdr": "🧮",
    "scan": "🔎",
    "ok": "✅",
    "warn": "⚠️",
    "err": "🛑",
    "sum": "📊",
    "tele": "🧭",
}

# ---------- Telemetry (optional) ----------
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

# ---------- Defaults ----------
DEFAULT_ROOT = "raw_data/synthetic/text"
DEFAULT_MULT = 1.3

# ---------- Streaming word count ----------
# Count "words" as contiguous non-whitespace runs, streaming with carry to avoid chunk-boundary errors.
NON_WS_RE = re.compile(r"\S+")
TRAIL_NON_WS_RE = re.compile(r"\S+$")

def stream_word_count(path: Path, *, chunk_bytes: int = 1 << 20) -> int:
    words = 0
    carry = ""  # trailing non-whitespace from previous chunk
    with open(path, "rb") as fb:
        while True:
            b = fb.read(chunk_bytes)
            if not b:
                break
            s = b.decode("utf-8", errors="ignore")
            work = carry + s
            # Exclude trailing partial token from counting
            m_tail = TRAIL_NON_WS_RE.search(work)
            tail = m_tail.group(0) if m_tail else ""
            countable = work[:-len(tail)] if tail else work
            words += len(NON_WS_RE.findall(countable))
            carry = tail
    if carry:
        words += 1
    return words

# ---------- Grouping ----------
def group_key_for(path: Path, mode: str) -> str:
    """
    mode:
      - 'prefix': filename before first '_' (default)
      - 'parent': immediate parent folder name
      - 'stem': filename without extension
      - 'ext': file extension
    """
    name = path.name
    if mode == "parent":
        return path.parent.name or ""
    if mode == "stem":
        return path.stem
    if mode == "ext":
        return path.suffix.lower()
    # prefix
    return name.split("_", 1)[0] if "_" in name else path.stem

# ---------- Worker ----------
def _worker_one(fp: str, mult: float, group_mode: str, verbose: bool) -> Tuple[str, int, int, int]:
    """
    Returns (group_key, words, tokens_est, file_size_bytes)
    """
    p = Path(fp)
    w = stream_word_count(p)
    toks = int(round(w * mult))
    if verbose:
        print(f"{E['ok']} {p} | words={w:,} tokens≈{toks:,}")
    try:
        size = p.stat().st_size
    except Exception:
        size = 0
    return (group_key_for(p, group_mode), w, toks, size)

# ---------- File expansion ----------
def _expand_files(inp: Optional[str], synth_root: Optional[str]) -> List[Path]:
    if inp:
        p = Path(inp)
        if p.is_file():
            return [p]
        if p.is_dir():
            return list(p.rglob("*.txt"))
        # glob
        return [Path(x) for x in glob.glob(inp, recursive=True)]
    # fallback to synth_root/*.txt (non-recursive, to match original behavior)
    root = Path(synth_root or DEFAULT_ROOT)
    return list(root.glob("*.txt"))

# ---------- CLI ----------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Crude token estimator for planning (tokens ≈ words * MULT). Prints per-pattern stats.")
    ap.add_argument("--in", dest="inp", help="Path | folder | glob (supports **). If omitted, uses --synth_root/*.txt")
    ap.add_argument("--synth_root", default=DEFAULT_ROOT, help="Default root folder when --in not provided")
    ap.add_argument("--mult", type=float, default=DEFAULT_MULT, help="Tokens-per-word multiplier")
    ap.add_argument("--group", choices=["prefix","parent","stem","ext"], default="prefix", help="Grouping strategy")
    ap.add_argument("--jobs", type=int, default=1, help="Workers: N, or -1 for all CPUs")
    ap.add_argument("--print_every", type=int, default=100, help="Heartbeat every N files")
    ap.add_argument("--json_out", type=str, default="", help="Optional JSON summary file (groups + totals)")
    ap.add_argument("--csv_out", type=str, default="", help="Optional CSV summary file (group,files,words,tokens,size_bytes)")
    ap.add_argument("--verbose", action="store_true", help="Per-file line with words/tokens")
    args = ap.parse_args(argv)

    files = _expand_files(args.inp, args.synth_root)
    if not files:
        print(f"{E['warn']} [EXIT] no synthetic files found")
        return 0

    # jobs
    jobs = max(1, (os.cpu_count() or 2)) if args.jobs in (-1, 0) else max(1, args.jobs)

    total = len(files)
    t0 = time.time()
    print(f"{E['hdr']} Synth token estimate | files={total} | jobs={jobs} | mult={args.mult} | group={args.group}")
    if args.verbose:
        print(_telemetry())

    # aggregate
    by_pat: Dict[str, Dict[str, int]] = {}  # group -> {files, words, tokens, size_bytes}
    processed = 0

    with ProcessPoolExecutor(max_workers=jobs) as ex:
        futs = [ex.submit(_worker_one, str(fp), args.mult, args.group, args.verbose) for fp in files]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                g, w, t, sz = fut.result()
                d = by_pat.setdefault(g, {"files": 0, "words": 0, "tokens": 0, "size_bytes": 0})
                d["files"] += 1
                d["words"] += w
                d["tokens"] += t
                d["size_bytes"] += sz
                processed += 1
            except Exception as e:
                print(f"{E['err']} worker failure :: {type(e).__name__}: {e}")

            # heartbeat
            if (i % max(1, args.print_every)) == 0 or i == total:
                elapsed = time.time() - t0
                rate = i / max(elapsed, 1e-6)
                eta = (total - i) / max(rate, 1e-6)
                print(f"{E['scan']} {i}/{total} processed | {rate:0.2f} files/s | ETA~{eta/60:0.1f} min  {_telemetry()}")

    # totals
    total_tokens = sum(d["tokens"] for d in by_pat.values())
    total_words = sum(d["words"] for d in by_pat.values())
    total_size = sum(d["size_bytes"] for d in by_pat.values())

    # output
    print("\n[SYNTH TOKEN ESTIMATE]")
    for pat in sorted(by_pat.keys()):
        d = by_pat[pat]
        print(f"{pat:18} files={d['files']:5d}  words={d['words']:,}  tokens≈{d['tokens']:,}")
    print(f"TOTAL words={total_words:,}  tokens≈{total_tokens:,}  size={total_size:,} bytes")

    if args.json_out:
        outp = Path(args.json_out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mult": args.mult,
            "group": args.group,
            "files": processed,
            "total_words": total_words,
            "total_tokens": total_tokens,
            "total_size_bytes": total_size,
            "groups": by_pat,
        }
        outp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
        print(f"{E['ok']} wrote JSON summary → {outp}")

    if args.csv_out:
        outp = Path(args.csv_out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        with outp.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["group", "files", "words", "tokens_est", "size_bytes"])
            for pat in sorted(by_pat.keys()):
                d = by_pat[pat]
                w.writerow([pat, d["files"], d["words"], d["tokens"], d["size_bytes"]])
            w.writerow(["__TOTAL__", processed, total_words, total_tokens, total_size])
        print(f"{E['ok']} wrote CSV summary → {outp}")

    elapsed = time.time() - t0
    print(f"\n{E['sum']} done | elapsed {elapsed:0.1f}s | {processed/max(elapsed,1e-6):0.2f} files/s")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
