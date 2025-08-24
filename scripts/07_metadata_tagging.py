# scripts/07_metadata_tagging.py
# ------------------------------------------------------------
# Lightweight metadata/tagging for cleaned literary text.
# - Streaming read (O(1) memory): full word count + chars
# - Structure probe from first N chars (play/poem/prose)
# - Source/collection from path, years from filename
# - Length bucket, reading time, coarse genre guess
# - Parallel over files/globs; loud heartbeat + ETA/telemetry
#
# NOTE (FIX): relpath is now *always relative* to the first anchor
# segment in {raw_data, cleaned_data, normalized_data}. If no anchor
# is present, we fall back to source/collection/filename (or filename).
# This prevents absolute paths from escaping the output root.
# ------------------------------------------------------------

from __future__ import annotations
from pathlib import Path
import argparse, glob, os, time, math, json
from typing import Dict, Any, Tuple, List, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed
import regex as re

# ---------- Emojis ----------
E = {
    "hdr": "🏷️",
    "scan": "🔎",
    "ok": "✅",
    "warn": "⚠️",
    "err": "🛑",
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

# -------- structure heuristics ----------
RE_CHAPTER = re.compile(r"^\s*CHAPTER\s+[IVXLCDM\d]+\b", re.I | re.M)
RE_PLAY_HEADER = re.compile(r"^\s*(ACT|SCENE)\b", re.I | re.M)
RE_CHARACTER_LINE = re.compile(r"^\s*[A-Z][A-Z][A-Z]+[.:]\s", re.M)  # DUNCAN: / HAMLET.
RE_POEM_SHORTLINES = re.compile(r"^(?:[^\n]{1,60}\n){3,}", re.M)

def detect_structure_probe(text: str) -> str:
    """Return 'prose' | 'play' | 'poem' using robust heuristics on a probe slice."""
    if RE_CHAPTER.search(text):
        return "prose"
    char_lines = len(RE_CHARACTER_LINE.findall(text[:200_000]))
    if RE_PLAY_HEADER.search(text) or char_lines >= 20:
        return "play"
    if RE_POEM_SHORTLINES.search(text):
        lines = [len(ln) for ln in text.splitlines() if ln.strip()]
        if lines and sorted(lines)[len(lines)//2] <= 60:
            return "poem"
    return "prose"

# -------- helpers ----------
# Years: include 1400s; skip Gutenberg tail like *_gutenberg_1692.txt
YEAR_RE = re.compile(r"(?<!\d)(14\d{2}|1[5-9]\d{2}|20\d{2})(?!\d)")
TOK_RE = re.compile(r"[A-Za-z']+")

TITLE_SPLIT = re.compile(r"[\\/_\-]+")

GENRE_HINTS = {
    "poem": {"poems","poetry","sonnet","ode","ballad","verse"},
    "play": {"act","scene","drama","tragedy","comedy"},
    "history": {"history","chronicle","campaign","travels","expedition","life of","memoir","colonization"},
    "science": {"treatise","anatomy","physiology","physics","chemistry","astronomy","mathematics","instrument"},
    "religion": {"sermon","catechism","psalms","gospel","doctrine","treatise on good works"},
    "philosophy": {"essay","treatise","dialogue","meditation"},
}

def guess_genre(name_lower: str, structure: str) -> str:
    if structure in ("poem","play"):
        return structure
    for g, kw in GENRE_HINTS.items():
        if any(k in name_lower for k in kw):
            return g
    return "prose"

def length_bucket(n_chars: int) -> str:
    if n_chars < 5_000: return "xs"
    if n_chars < 20_000: return "s"
    if n_chars < 80_000: return "m"
    if n_chars < 250_000: return "l"
    return "xl"

def reading_time_minutes(n_words: int) -> int:
    # ~230 wpm default
    return max(1, math.ceil(n_words / 230))

def extract_years_from_name(p: Path) -> List[int]:
    name = p.name
    lower = name.lower()
    yrs = set()
    for m in YEAR_RE.finditer(name):
        s = m.start()
        window = lower[max(0, s-16):s]
        if "gutenberg_" in window:
            continue
        yrs.add(int(m.group(0)))
    return sorted(yrs)[:3]

def source_from_path(p: Path) -> Tuple[str, str]:
    """
    Returns (source, collection)
    - source = the first folder under {raw_data|cleaned_data|normalized_data}
    - collection = the next folder if present; empty string if file directly under source
    Fallback: if none found, best-effort from path head.
    """
    parts = list(p.parts)
    anchors = {"raw_data", "cleaned_data", "normalized_data"}
    idx = -1
    for a in anchors:
        if a in parts:
            idx = parts.index(a)
            break
    if idx >= 0:
        rest = parts[idx+1:]
        if not rest:
            return "", ""
        source = rest[0]
        collection = ""
        if len(rest) >= 2 and not rest[1].lower().endswith(".txt"):
            collection = rest[1]
        return source, collection
    # fallback
    if len(parts) >= 2:
        return parts[-2], ""
    return "", ""

def rel_from_anchors(p: Path) -> Path:
    """
    Make a *relative* path anchored after {raw_data|cleaned_data|normalized_data}.
    Fallback to source/collection/filename or just filename.
    """
    parts = list(p.parts)
    anchors = {"raw_data", "cleaned_data", "normalized_data"}
    for a in anchors:
        if a in parts:
            idx = parts.index(a)
            rest = parts[idx+1:]
            if rest:
                return Path(*rest)
            return Path(p.name)
    # fallback using source_from_path
    src, coll = source_from_path(p)
    crumbs = [q for q in [src, coll, p.name] if q]
    return Path(*crumbs) if crumbs else Path(p.name)

# --- NEW: tag_metadata(path, cleaned_text) for orchestrator use ---

def tag_metadata(fp: Path, cleaned_text: str, *, struct_probe_chars: int = 200_000) -> Dict[str, Any]:
    """
    Build a metadata record using the *cleaned* text already in memory.
    Ensures relpath is relative (see rel_from_anchors).
    """
    name_lower = fp.name.lower()
    structure = detect_structure_probe(cleaned_text[:struct_probe_chars])
    n_chars = len(cleaned_text)
    n_words = len(TOK_RE.findall(cleaned_text))
    src, coll = source_from_path(fp)
    rel = rel_from_anchors(fp)
    rec = {
        "source": src,
        "collection": coll,
        "filename": fp.name,
        "relpath": str(rel).replace("\\", "/"),
        "structure": structure,
        "years": extract_years_from_name(fp),
        "length_chars": n_chars,
        "length_words": n_words,
        "length_bucket": length_bucket(n_chars),
        "reading_time_min": reading_time_minutes(n_words),
        "genre": guess_genre(name_lower, structure),
    }
    return rec

# -------- streaming tokenizer/charcounter with probe ----------

def stream_tag(path: Path, *, struct_probe_chars: int = 200_000, chunk_bytes: int = 1<<20) -> Dict[str, Any]:
    """
    Stream file to compute:
      - n_chars (decoded), n_words (token count), probe slice for structure
    Returns a metadata dict (without genre yet).
    """
    total_chars = 0
    words = 0
    tok_carry = ""

    probe_buf: List[str] = []
    probe_left = struct_probe_chars

    with open(path, "rb") as fb:
        while True:
            b = fb.read(chunk_bytes)
            if not b:
                break
            s = b.decode("utf-8", errors="ignore")
            total_chars += len(s)

            # structure probe collect
            if probe_left > 0:
                take = s[:probe_left]
                probe_buf.append(take)
                probe_left -= len(take)

            # tokenization with carry
            work = tok_carry + s
            tokens = list(TOK_RE.finditer(work))
            start_offset = 1 if tok_carry else 0
            words += max(0, len(tokens) - start_offset)
            # new carry if chunk ends with a partial token
            m_tail = re.search(r"[A-Za-z']+$", s)
            tok_carry = m_tail.group(0) if m_tail else ""

    # finalize remaining carry token
    if tok_carry:
        words += 1

    probe_text = "".join(probe_buf)
    structure = detect_structure_probe(probe_text)

    n_chars = total_chars
    n_words = words

    return {
        "structure": structure,
        "length_chars": n_chars,
        "length_words": n_words,
        "length_bucket": length_bucket(n_chars),
        "reading_time_min": reading_time_minutes(n_words),
    }

def build_record(fp: Path, struct_probe_chars: int) -> Dict[str, Any]:
    src, coll = source_from_path(fp)
    base = stream_tag(fp, struct_probe_chars=struct_probe_chars)
    rel = rel_from_anchors(fp)
    rec = {
        "source": src,
        "collection": coll,
        "filename": fp.name,
        "relpath": str(rel).replace("\\", "/"),  # <-- always relative
        "structure": base["structure"],
        "years": extract_years_from_name(fp),
        "length_chars": base["length_chars"],
        "length_words": base["length_words"],
        "length_bucket": base["length_bucket"],
        "reading_time_min": base["reading_time_min"],
    }
    rec["genre"] = guess_genre(fp.name.lower(), rec["structure"])
    return rec

# ---------------- Worker ----------------
def _worker_one(fp: str, struct_probe_chars: int, verbose: bool) -> Tuple[str, Dict[str, Any]]:
    p = Path(fp)
    rec = build_record(p, struct_probe_chars)
    if verbose:
        print(f"{E['ok']} {p} | {rec['structure']}, {rec['genre']}, "
              f"{rec['length_words']}w/{rec['length_chars']}c, "
              f"{rec['length_bucket']}, {rec['reading_time_min']}min, years={rec['years']}")
    return (str(p), rec)

# ---------------- Path expansion ----------------
def _expand_paths(inp: str) -> List[Path]:
    p = Path(inp)
    if p.is_file():
        return [p]
    if p.is_dir():
        return list(p.rglob("*.txt"))
    return [Path(x) for x in glob.glob(inp, recursive=True)]

# ---------------- CLI ----------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Metadata/Tagging for cleaned literary text (streaming; parallel).")
    ap.add_argument("--in", dest="inp", required=True, help="Path | folder | glob (supports **)")
    ap.add_argument("--jsonl_out", help="Write JSONL here (one record per file)")
    ap.add_argument("--jobs", type=int, default=1, help="Workers: N, or -1 for all CPUs")
    ap.add_argument("--print_every", type=int, default=50, help="Heartbeat every N files")
    ap.add_argument("--struct_probe_chars", type=int, default=200000, help="Chars used to detect structure")
    ap.add_argument("--verbose", action="store_true", help="Per-file line with rich info")
    args = ap.parse_args(argv)

    paths = _expand_paths(args.inp)
    if not paths:
        print(f"{E['err']} No files matched: {args.inp}")
        return 2

    # jobs
    jobs = max(1, (os.cpu_count() or 2)) if args.jobs in (-1, 0) else max(1, args.jobs)

    # JSONL out
    outf = None
    if args.jsonl_out:
        outp = Path(args.jsonl_out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outf = outp.open("w", encoding="utf-8", newline="\n")

    total = len(paths)
    t0 = time.time()
    print(f"{E['hdr']} Tagging start | files={total} | jobs={jobs} | probe={args.struct_probe_chars} chars")
    if args.verbose:
        print(_telemetry())

    tagged = 0

    with ProcessPoolExecutor(max_workers=jobs) as ex:
        futs = [ex.submit(_worker_one, str(fp), args.struct_probe_chars, args.verbose) for fp in paths]

        for i, fut in enumerate(as_completed(futs), 1):
            try:
                path, rec = fut.result()
                if outf:
                    outf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                elif not args.verbose:
                    print(json.dumps(rec, ensure_ascii=False))
                tagged += 1
            except Exception as e:
                print(f"{E['err']} worker failure :: {type(e).__name__}: {e}")

            # heartbeat
            if (i % max(1, args.print_every)) == 0 or i == total:
                elapsed = time.time() - t0
                rate = i / max(elapsed, 1e-6)
                eta = (total - i) / max(rate, 1e-6)
                print(f"{E['scan']} {i}/{total} processed | {rate:0.2f} files/s | ETA~{eta/60:0.1f} min  {_telemetry()}")

    if outf:
        outf.close()

    elapsed = time.time() - t0
    print(f"\n{E['sum']} tagged {tagged}/{total} | elapsed {elapsed:0.1f}s | {total/max(elapsed,1e-6):0.2f} files/s")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
