# scripts/03_language_filter.py
# ------------------------------------------------------------
# English language detector (robust ensemble, very loud on demand)
# - fastText (lid.176.ftz) + langid + heuristics (stopword & ASCII ratio)
# - Samples head/middle/tail bytes to avoid metadata bias
# - Multiprocess over folders/globs; prints *a lot* so it never feels stuck
# - Gracefully degrades when fastText or model file is missing
#
# CLI examples (Windows):
#   python scripts\03_language_filter.py --in "raw_data\gutenberg\**\*.txt" --jobs -1 --strict 0.95 --verbose
#   python scripts\03_language_filter.py --in "raw_data\old_bailey" --list_kept kept.txt --list_dropped dropped.txt
#
# Notes:
# - GPU not used (CPU-bound text ops). Use --jobs to saturate CPU.
# - Each worker lazily loads fastText once; if lid.176.ftz is absent, it auto-falls back.
# - If RAM is tight, limit --jobs so multiple fastText copies don’t crowd memory.
# ------------------------------------------------------------

from __future__ import annotations
import argparse, os, sys, glob, time, math
from pathlib import Path
from typing import Tuple, Dict, Any, List, Optional
import regex as re
from concurrent.futures import ProcessPoolExecutor, as_completed

# ---------- Optional deps ----------
_HAS_LANGID = True
try:
    import langid  # pure-Python
except Exception:
    _HAS_LANGID = False

_HAS_FASTTEXT = True
_FT_MODEL = None   # per-process global
try:
    import fasttext  # try fasttext-wheel on Windows
except Exception:
    _HAS_FASTTEXT = False

try:
    import psutil
    _HAS_PSUTIL = True
except Exception:
    _HAS_PSUTIL = False

# ---------- fastText model search ----------
DEFAULT_FT_PATHS = [
    Path(__file__).parent / "models" / "lid.176.ftz",
    Path.cwd() / "models" / "lid.176.ftz",
]

# ---------- Emojis ----------
E = {
    "hdr": "🧠",
    "load": "📦",
    "scan": "🔎",
    "ok": "✅",
    "drop": "🗑️",
    "warn": "⚠️",
    "err": "🛑",
    "step": "⚙️",
    "sum": "📊",
    "tele": "🧭",
}

# ---------- Heuristic sets ----------
_EN_STOPWORDS = {
    "the","and","to","of","a","in","that","is","it","for","on","as","with","was","be","by",
    "he","she","i","you","we","they","his","her","not","from","this","at","or","but"
}

ASCII_WORD_RE = re.compile(r"[A-Za-z']+")
ASCII_LETTER_RE = re.compile(r"[A-Za-z]")

# ---------- Helpers ----------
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

def tolerant_decode(raw: bytes) -> str:
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="ignore")

def _stopword_coverage(sample: str) -> float:
    toks = ASCII_WORD_RE.findall(sample.lower())
    if not toks:
        return 0.0
    hits = sum(1 for t in toks if t in _EN_STOPWORDS)
    return hits / max(1, len(toks))

def _ascii_letter_ratio(sample: str) -> float:
    if not sample:
        return 0.0
    letters = len(ASCII_LETTER_RE.findall(sample))
    return letters / max(1, len(sample))

def _softmax(xs: List[float]) -> List[float]:
    if not xs:
        return []
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    return [e / (s + 1e-12) for e in exps]

def _slice_three_windows(path: Path, sample_bytes: int = 8000) -> str:
    """
    Read up to ~3 * sample_bytes from head, middle, tail (bytes) and decode tolerantly.
    This avoids scanning entire large files while keeping language cues robust.
    """
    try:
        size = path.stat().st_size
    except Exception:
        size = 0
    if size <= sample_bytes * 2:
        # small file: just read all (fast path)
        with open(path, "rb") as f:
            return tolerant_decode(f.read())

    with open(path, "rb") as f:
        head = f.read(sample_bytes)
        mid_pos = max(0, (size // 2) - (sample_bytes // 2))
        try:
            f.seek(mid_pos)
            mid = f.read(sample_bytes)
        except Exception:
            mid = b""
        try:
            f.seek(max(0, size - sample_bytes))
            tail = f.read(sample_bytes)
        except Exception:
            tail = b""
    return tolerant_decode(head + b"\n" + mid + b"\n" + tail)

# ---------- Model loading (per process) ----------
def _load_fasttext_if_available(model_path: Optional[Path] = None, verbose: bool = False) -> None:
    global _FT_MODEL, _HAS_FASTTEXT
    if not _HAS_FASTTEXT or _FT_MODEL is not None:
        return
    paths = []
    if model_path:
        paths.append(Path(model_path))
    paths.extend(DEFAULT_FT_PATHS)
    for p in paths:
        if p and p.exists():
            if verbose:
                print(f"{E['load']} loading fastText model: {p}", flush=True)
            _FT_MODEL = fasttext.load_model(str(p))
            return
    # If model missing, disable FT gracefully
    _HAS_FASTTEXT = False
    if verbose:
        print(f"{E['warn']} fastText model not found (searched: {[str(x) for x in paths]}) — falling back to langid.", flush=True)

# ---------- Core per-text inference ----------
def _score_text(text: str) -> Dict[str, Any]:
    """Return individual model signals and heuristics for a given text sample."""
    sample = (text or "").replace("\r", "\n")
    # fastText
    lab_ft, p_ft = None, None
    if _HAS_FASTTEXT and _FT_MODEL is not None:
        try:
            lbls, probs = _FT_MODEL.predict(sample.replace("\n", " ") or "a", k=1)
            lab_ft = (lbls[0].replace("__label__", "") if lbls else None)
            p_ft = float(probs[0]) if probs else None
        except Exception:
            lab_ft, p_ft = None, None

    # langid
    lab_lid, p_lid = None, None
    if _HAS_LANGID:
        try:
            ranked = langid.rank(sample or "a")
            if ranked:
                lab_lid = ranked[0][0]
                topk = ranked[:5]
                langs = [l for (l, s) in topk]
                scores = [s for (l, s) in topk]
                probs = _softmax(scores)
                p_lid = probs[langs.index('en')] if 'en' in langs else 0.0
        except Exception:
            try:
                lab_lid2, score = langid.classify(sample or "a")
                lab_lid = lab_lid2
                p_lid = 0.98 if lab_lid == 'en' else 0.01
            except Exception:
                lab_lid, p_lid = None, None

    cov = _stopword_coverage(sample)
    ascii_ratio = _ascii_letter_ratio(sample)

    return {
        "fasttext_label": lab_ft or "",
        "fasttext_prob": p_ft if p_ft is not None else -1.0,
        "langid_label": lab_lid or "",
        "langid_prob": p_lid if p_lid is not None else -1.0,
        "stopword_coverage": cov,
        "ascii_ratio": ascii_ratio,
    }

def is_english(text: str, strict: float = 0.95) -> Tuple[bool, float, Dict[str, Any]]:
    """
    Returns (keep, prob_en, details)
      - keep: whether this qualifies as English
      - prob_en: combined/confidence score in [0,1]
      - details: per-model signals and heuristics
    """
    sig = _score_text(text)

    p_ft = sig["fasttext_prob"] if sig["fasttext_prob"] >= 0 else None
    lab_ft = sig["fasttext_label"] or None
    p_lid = sig["langid_prob"] if sig["langid_prob"] >= 0 else None
    lab_lid = sig["langid_label"] or None
    cov = sig["stopword_coverage"]
    ascii_ratio = sig["ascii_ratio"]

    cov_n = min(cov / 0.14, 1.0)          # ~0.14 ≈ typical English stopword rate on long text
    ascii_n = min(max((ascii_ratio - 0.45) / 0.40, 0.0), 1.0)  # ~0.45–0.85 normalized

    # Combine logic (calibrated for robustness on archaic/poetry/prose)
    # Priority: when labels say "en", trust; otherwise rely on heuristics more.
    if p_ft is not None and lab_ft == "en":
        if p_lid is not None and lab_lid == "en":
            p = 0.50 * p_ft + 0.35 * p_lid + 0.10 * cov_n + 0.05 * ascii_n
        else:
            p = 0.70 * p_ft + 0.15 * cov_n + 0.15 * ascii_n
        keep = p >= strict
        sig["combined"] = p
        sig["rule"] = "ft_en(+lid?)"
        return keep, float(p), sig

    if p_lid is not None and lab_lid == "en":
        p = 0.75 * p_lid + 0.15 * cov_n + 0.10 * ascii_n
        keep = (p >= strict) or (p >= 0.70 and cov >= 0.10)
        sig["combined"] = p
        sig["rule"] = "lid_en"
        return keep, float(p), sig

    # Neither claims English — allow strong heuristics to salvage obvious English text
    p = 0.50 * (p_ft or 0.0) + 0.20 * (p_lid or 0.0) + 0.20 * cov_n + 0.10 * ascii_n
    keep = (p >= strict) or (p >= 0.80 and cov >= 0.12 and ascii_ratio >= 0.70)
    sig["combined"] = p
    sig["rule"] = "heuristic"
    return keep, float(p), sig

# ---------- Worker ----------
def _worker_one(
    path: str,
    strict: float,
    sample_bytes: int,
    ft_model_path: Optional[str],
    verbose: bool,
) -> Tuple[str, bool, float, Dict[str, Any], Optional[str]]:
    """
    Process a single file path.
    Returns (path, keep, prob, details, error_msg_if_any)
    """
    try:
        # per-process lazy model load
        _load_fasttext_if_available(Path(ft_model_path) if ft_model_path else None, verbose=False)
        sample = _slice_three_windows(Path(path), sample_bytes=sample_bytes)
        keep, prob, det = is_english(sample, strict=strict)
        return (path, keep, prob, det, None)
    except Exception as e:
        return (path, False, 0.0, {}, f"{type(e).__name__}: {e}")

# ---------- CLI ----------
def _expand_paths(inp: str) -> List[Path]:
    p = Path(inp)
    if p.is_file():
        return [p]
    if p.is_dir():
        return list(p.rglob("*.txt"))
    # glob pattern
    return [Path(x) for x in glob.glob(inp, recursive=True)]

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="English detector (fastText + langid ensemble) with multiprocess folder/glob support."
    )
    ap.add_argument("--in", dest="inp", required=True, help="Path to .txt, directory, or glob (e.g., raw_data\\gutenberg\\**\\*.txt)")
    ap.add_argument("--strict", type=float, default=0.95, help="Min combined confidence to accept English")
    ap.add_argument("--jobs", type=int, default=1, help="Workers: N, or -1 for all CPUs (beware RAM with fastText)")
    ap.add_argument("--sample_bytes", type=int, default=8000, help="Bytes per window (head/middle/tail)")
    ap.add_argument("--fasttext_model", type=str, default="", help="Optional explicit path to lid.176.ftz")
    ap.add_argument("--list_kept", type=str, default="", help="Write kept file paths to this .txt")
    ap.add_argument("--list_dropped", type=str, default="", help="Write dropped file paths to this .txt")
    ap.add_argument("--verbose", action="store_true", help="Excessive per-file logs with emojis/telemetry")
    ap.add_argument("--print_every", type=int, default=50, help="Status heartbeat every N files")
    args = ap.parse_args(argv)

    paths = _expand_paths(args.inp)
    if not paths:
        print(f"{E['err']} No files matched: {args.inp}")
        return 2

    if args.jobs == -1 or args.jobs == 0:
        jobs = max(1, (os.cpu_count() or 2) - 0)
    else:
        jobs = max(1, args.jobs)

    # Pre-flight model discovery (main process only for user feedback)
    if _HAS_FASTTEXT:
        _load_fasttext_if_available(Path(args.fasttext_model) if args.fasttext_model else None, verbose=args.verbose)
        if _FT_MODEL is not None and args.verbose:
            print(f"{E['ok']} fastText active", flush=True)
    else:
        if args.verbose:
            print(f"{E['warn']} fastText wheel not importable — using langid + heuristics only.", flush=True)

    total = len(paths)
    kept_count = 0
    dropped_count = 0
    t0 = time.time()

    kept_list: List[str] = []
    drop_list: List[str] = []

    print(f"{E['hdr']} Starting scan of {total} files | jobs={jobs} | strict={args.strict} | sample_bytes={args.sample_bytes}")
    if args.verbose:
        print(_telemetry())

    # Multiprocess pool
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        futs = []
        for fp in paths:
            futs.append(
                ex.submit(
                    _worker_one,
                    str(fp),
                    args.strict,
                    args.sample_bytes,
                    args.fasttext_model if args.fasttext_model else "",
                    args.verbose,
                )
            )

        # Progress loop
        for i, fut in enumerate(as_completed(futs), 1):
            path, keep, prob, det, err = fut.result()
            if err:
                print(f"{E['err']} {path} :: {err}")
                dropped_count += 1
                drop_list.append(path)
            else:
                if keep:
                    kept_count += 1
                    kept_list.append(path)
                    if args.verbose:
                        print(f"{E['ok']} KEEP p={prob:0.3f} | FT={det.get('fasttext_label','')}/{det.get('fasttext_prob',-1):0.3f} "
                              f"| LID={det.get('langid_label','')}/{det.get('langid_prob',-1):0.3f} "
                              f"| cov={det.get('stopword_coverage',0):0.3f} | ascii={det.get('ascii_ratio',0):0.3f} "
                              f"| rule={det.get('rule','?')} | {path}")
                else:
                    dropped_count += 1
                    drop_list.append(path)
                    if args.verbose:
                        print(f"{E['drop']} DROP p={prob:0.3f} | FT={det.get('fasttext_label','')}/{det.get('fasttext_prob',-1):0.3f} "
                              f"| LID={det.get('langid_label','')}/{det.get('langid_prob',-1):0.3f} "
                              f"| cov={det.get('stopword_coverage',0):0.3f} | ascii={det.get('ascii_ratio',0):0.3f} "
                              f"| rule={det.get('rule','?')} | {path}")

            # Heartbeat
            if (i % max(1, args.print_every)) == 0 or i == total:
                elapsed = time.time() - t0
                rate = i / max(elapsed, 1e-6)
                eta = (total - i) / max(rate, 1e-6)
                print(f"{E['scan']} {i}/{total} done | keep={kept_count} drop={dropped_count} "
                      f"| {rate:0.2f} files/s | ETA~{eta/60:0.1f} min  {_telemetry()}")

    # Write lists if requested
    if args.list_kept:
        with open(args.list_kept, "w", encoding="utf-8") as f:
            f.write("\n".join(kept_list))
    if args.list_dropped:
        with open(args.list_dropped, "w", encoding="utf-8") as f:
            f.write("\n".join(drop_list))

    # Summary
    elapsed = time.time() - t0
    pct = (kept_count / total * 100.0) if total else 0.0
    print(f"\n{E['sum']} kept {kept_count}/{total} ({pct:0.1f}%) | elapsed {elapsed:0.1f}s | {kept_count/ max(elapsed,1e-6):0.2f} files/s")
    if not _HAS_FASTTEXT:
        print(f"{E['warn']} fastText not active (wheel/model missing). Using langid-only + heuristics fallback.")

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
