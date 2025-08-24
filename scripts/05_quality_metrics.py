# scripts/05_quality_metrics.py
# ------------------------------------------------------------
# Fast quality metrics for literary text (no transformers).
# - Streaming metrics (O(1) memory) + structure probe
# - Parallel over files/globs; loud heartbeat with ETA/telemetry
# - Outputs decision + 0..1 score; optional JSONL
#
# Examples (Windows):
#   python scripts\05_quality_metrics.py --in "cleaned_data\**\*.txt" --jobs -1 --jsonl_out reports\qmetrics.jsonl --verbose
#   python scripts\05_quality_metrics.py --in cleaned_data\gutenberg --print_every 100
#   python scripts\05_quality_metrics.py --in some.txt
# ------------------------------------------------------------

from __future__ import annotations
from pathlib import Path
import argparse, glob, zlib, math, os, time, json
import statistics as stats  # only used if we fall back; streaming path preferred
import regex as re
from typing import Dict, Any, Tuple, List, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed

# ---------- Emojis ----------
E = {
    "hdr": "🧭",
    "scan": "🔎",
    "ok": "✅",
    "warn": "⚠️",
    "err": "🛑",
    "sum": "📊",
    "tele": "🧮",
}

# ---------- Optional telemetry ----------
try:
    import psutil
    _HAS_PSUTIL = True
except Exception:
    _HAS_PSUTIL = False
# --- NEW: cheap_metrics(text) and detect_structure(text) for in-memory use ---

def cheap_metrics(text: str) -> dict:
    """
    Compute the same metrics as stream_metrics(), but on an in-memory string.
    Returns the metrics dict with keys: chars, words, alpha, digitsym, compr, stopw, avglen, stdev
    """
    import zlib, math, regex as re
    # reuse globals: EN_SW, TOK_RE, RE_PLAY_HEADER, RE_CHARACTER_LINE, RE_POEM_SHORTLINES
    s = text.replace("\r\n", "\n").replace("\r", "\n")

    total_chars = len(s)
    alpha_count = sum(ch.isalpha() for ch in s)
    digitsym_count = sum((not ch.isalnum()) and (ch not in " \n\t") for ch in s)

    # words + stopwords
    tokens = list(TOK_RE.finditer(s))
    words = len(tokens)
    stop_hits = sum(1 for m in tokens if m.group(0).lower() in EN_SW)

    # line stats (non-empty lines)
    lines = [ln for ln in s.splitlines() if ln.strip()]
    n_lines = len(lines)
    if n_lines > 0:
        lens = [len(ln) for ln in lines]
        avglen = sum(lens) / n_lines
        # population stdev to match Welford logic closely enough for scoring
        mean = avglen
        stdev = (sum((L - mean) ** 2 for L in lens) / n_lines) ** 0.5 if n_lines > 1 else 0.0
    else:
        avglen = 0.0
        stdev = 0.0

    # compression ratio (raw/compressed)
    comp = zlib.compress(s.encode("utf-8"), 6)
    compr_ratio = (len(s.encode("utf-8")) / max(1, len(comp))) if s else 10.0

    alpha_ratio = (alpha_count / total_chars) if total_chars else 0.0
    digitsym_ratio = (digitsym_count / total_chars) if total_chars else 1.0
    stop_ratio = (stop_hits / words) if words else 0.0

    return dict(
        chars=total_chars,
        words=words,
        alpha=alpha_ratio,
        digitsym=digitsym_ratio,
        compr=compr_ratio,
        stopw=stop_ratio,
        avglen=avglen,
        stdev=stdev,
    )

def detect_structure(text: str) -> str | None:
    """Mirror detect_structure_probe behavior on an in-memory slice."""
    probe = text[:200_000]
    return detect_structure_probe(probe)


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

# ---------------- Stopwords (small, stable) ----------------
EN_SW = {
    "the","and","to","of","a","in","that","is","it","for","on","as","with","was","be","by",
    "he","she","i","you","we","they","his","her","not","from","this","at","or","but","are",
    "an","have","had","which","were","their","them","one","all","so","if","no","do","my"
}
TOK_RE = re.compile(r"[A-Za-z']+")

# ---------------- Structure heuristics ----------------
RE_PLAY_HEADER = re.compile(r"^\s*(ACT|SCENE)\b", re.I | re.M)
RE_CHARACTER_LINE = re.compile(r"^\s*[A-Z][A-Z][A-Z]+[.:]\s", re.M)  # DUNCAN: ...
RE_POEM_SHORTLINES = re.compile(r"^(?:[^\n]{1,60}\n){3,}", re.M)

def detect_structure_probe(text_slice: str) -> str | None:
    """Probe a slice (e.g., first 20–50k chars)."""
    if RE_PLAY_HEADER.search(text_slice):
        return "play"
    if len(RE_CHARACTER_LINE.findall(text_slice[:20000])) >= 8:
        return "play"
    if RE_POEM_SHORTLINES.search(text_slice):
        lines = [len(ln) for ln in text_slice.splitlines() if ln.strip()]
        if lines:
            med = sorted(lines)[len(lines)//2]
            if med <= 60:
                return "poem"
    return None

# ---------------- Streaming metrics ----------------
def stream_metrics(path: Path, *, struct_probe_chars: int = 20000, chunk_bytes: int = 1 << 20) -> Tuple[dict, Optional[str]]:
    """
    Compute metrics by streaming bytes; no full-file load.
    Returns (metrics_dict, structure|None).
    """
    # Streaming state
    total_chars = 0
    alpha_count = 0
    digitsym_count = 0

    words = 0
    stop_hits = 0
    tok_carry = ""

    # line stats via Welford (non-empty lines only)
    n_lines = 0
    mean_len = 0.0
    M2 = 0.0
    line_carry = ""

    # compression (streaming)
    comp = zlib.compressobj(level=6)
    comp_len = 0
    raw_len = 0

    # structure probe buffer
    probe_buf: List[str] = []
    probe_left = struct_probe_chars

    with open(path, "rb") as fb:
        while True:
            b = fb.read(chunk_bytes)
            if not b:
                break
            raw_len += len(b)
            comp_len += len(comp.compress(b))

            # decode defensively
            s = b.decode("utf-8", errors="ignore")
            total_chars += len(s)
            alpha_count += sum(ch.isalpha() for ch in s)
            digitsym_count += sum((not ch.isalnum()) and (ch not in " \n\t") for ch in s)

            # structure probe collect
            if probe_left > 0:
                take = s[:probe_left]
                probe_buf.append(take)
                probe_left -= len(take)

            # tokenization with carry
            work = tok_carry + s
            tokens = list(TOK_RE.finditer(work))
            start_offset = 1 if tok_carry else 0
            for m in tokens[start_offset:]:
                t = m.group(0).lower()
                words += 1
                if t in EN_SW:
                    stop_hits += 1
            # new carry if chunk ends with a partial token
            m_tail = re.search(r"[A-Za-z']+$", s)
            tok_carry = m_tail.group(0) if m_tail else ""

            # line stats with carry
            work_lines = (line_carry + s).splitlines(keepends=True)
            if work_lines and (not work_lines[-1].endswith("\n")):
                # last is partial; keep as carry
                line_carry = work_lines[-1]
                work_lines = work_lines[:-1]
            else:
                line_carry = ""

            for ln in work_lines:
                ln_nl = ln.endswith("\n")
                core = ln[:-1] if ln_nl else ln
                if core.strip():
                    L = len(core)
                    n_lines += 1
                    delta = L - mean_len
                    mean_len += delta / n_lines
                    M2 += delta * (L - mean_len)

    # finalize compression
    comp_len += len(comp.flush())

    # finalize leftover carry
    if tok_carry:
        words += 1
        if tok_carry.lower() in EN_SW:
            stop_hits += 1
    if line_carry.strip():
        L = len(line_carry)
        n_lines += 1
        delta = L - mean_len
        mean_len += delta / n_lines
        M2 += delta * (L - mean_len)

    stdev = math.sqrt(M2 / n_lines) if n_lines > 1 else 0.0
    stop_ratio = (stop_hits / words) if words else 0.0
    alpha_ratio = (alpha_count / total_chars) if total_chars else 0.0
    digitsym_ratio = (digitsym_count / total_chars) if total_chars else 1.0
    compr_ratio = (raw_len / max(1, comp_len)) if raw_len else 10.0

    metrics = dict(
        chars=total_chars,
        words=words,
        alpha=alpha_ratio,
        digitsym=digitsym_ratio,
        compr=compr_ratio,
        stopw=stop_ratio,
        avglen=mean_len if n_lines > 0 else 0.0,
        stdev=stdev,
    )

    # detect structure from probe
    struct = detect_structure_probe("".join(probe_buf)) if probe_buf else None
    return metrics, struct

# ---------------- Scoring ----------------
def quality_score(metrics: dict, structured: str | None) -> float:
    # Normalize components
    compr_norm = min(metrics["compr"] / 6.0, 1.0)                 # >6 ≈ very repetitive/compressible
    stopw_band = 1.0 - min(abs(metrics["stopw"] - 0.45) / 0.45, 1.0)
    struct_bonus = 0.12 if structured in {"play", "poem"} else 0.0

    # Weighted sum → [0,1]
    score = (0.30 * metrics["alpha"] +
             0.20 * (1.0 - compr_norm) +
             0.20 * stopw_band +
             0.20 * 0.5 +            # small bias to mid
             0.10 * struct_bonus)
    return max(0.0, min(score, 1.0))

def decision(metrics: dict, score: float, structured: str | None, *, min_chars: int = 500) -> str:
    # Guardrails — don’t punish structured short texts
    if structured is None:
        if metrics["alpha"] < 0.60 or metrics["digitsym"] > 0.35:
            return "drop"
        if metrics["chars"] < min_chars:
            return "drop"
    else:
        if metrics["chars"] < 200:
            return "drop"

    if score >= 0.50:
        return "keep"
    if score >= 0.30:
        return "keep_downweight"
    return "drop"

# ---------------- Worker ----------------
def _process_one(path: str, struct_probe_chars: int, min_chars: int, verbose: bool) -> Tuple[str, dict, str, float, str]:
    """
    Returns (path, metrics, structure, score, decision)
    """
    p = Path(path)
    m, struct = stream_metrics(p, struct_probe_chars=struct_probe_chars)
    sc = quality_score(m, struct)
    dec = decision(m, sc, struct, min_chars=min_chars)
    if verbose:
        print(f"{E['ok']} {dec.upper():15} score={sc:0.3f} "
              f"alpha={m['alpha']:.3f} digitsym={m['digitsym']:.3f} "
              f"compr={m['compr']:.2f} stopw={m['stopw']:.3f} "
              f"avglen={m['avglen']:.1f} stdev={m['stdev']:.1f} "
              f"struct={struct or '-'} | {path}", flush=True)
    return (path, m, struct or "", sc, dec)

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
    ap = argparse.ArgumentParser(
        description="Compute fast quality metrics for text files (streaming; no transformers)."
    )
    ap.add_argument("--in", dest="inp", required=True, help="Path | folder | glob (supports **)")
    ap.add_argument("--jsonl_out", help="Write JSONL metrics to this file")
    ap.add_argument("--jobs", type=int, default=1, help="Workers: N, or -1 for all CPUs")
    ap.add_argument("--print_every", type=int, default=50, help="Heartbeat every N files")
    ap.add_argument("--struct_probe_chars", type=int, default=20000, help="Chars used to detect structure")
    ap.add_argument("--min_chars", type=int, default=500, help="Drop unstructured texts shorter than this")
    ap.add_argument("--verbose", action="store_true", help="Per-file line with metrics and decision")
    args = ap.parse_args(argv)

    paths = _expand_paths(args.inp)
    if not paths:
        print(f"{E['err']} No files matched: {args.inp}")
        return 2

    # jobs
    if args.jobs in (-1, 0):
        jobs = max(1, (os.cpu_count() or 2))
    else:
        jobs = max(1, args.jobs)

    # JSONL out
    outf = None
    if args.jsonl_out:
        out_fp = Path(args.jsonl_out)
        out_fp.parent.mkdir(parents=True, exist_ok=True)
        outf = out_fp.open("w", encoding="utf-8", newline="\n")

    total = len(paths)
    kept = 0
    t0 = time.time()

    print(f"{E['hdr']} Quality scan starting | files={total} | jobs={jobs} | probe={args.struct_probe_chars} chars")
    if args.verbose:
        print(_telemetry())

    # Run pool
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        futs = [ex.submit(_process_one, str(fp), args.struct_probe_chars, args.min_chars, args.verbose) for fp in paths]

        for i, fut in enumerate(as_completed(futs), 1):
            try:
                path, m, struct, sc, dec = fut.result()
                if dec.startswith("keep"):
                    kept += 1
                rec = {
                    "path": path,
                    "metrics": m,
                    "structure": struct,
                    "score": round(sc, 3),
                    "decision": dec
                }
                if outf:
                    outf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                elif not args.verbose:
                    # terse default line
                    print(f"{dec.upper():15} score={sc:0.3f} "
                          f"alpha={m['alpha']:.3f} digitsym={m['digitsym']:.3f} "
                          f"compr={m['compr']:.2f} stopw={m['stopw']:.3f} "
                          f"avglen={m['avglen']:.1f} stdev={m['stdev']:.1f} "
                          f"struct={struct or '-'} | {path}")
            except Exception as e:
                print(f"{E['err']} worker failure :: {type(e).__name__}: {e}")

            # heartbeat
            if (i % max(1, args.print_every)) == 0 or i == total:
                elapsed = time.time() - t0
                rate = i / max(elapsed, 1e-6)
                eta = (total - i) / max(rate, 1e-6)
                print(f"{E['scan']} {i}/{total} processed | keep={kept} "
                      f"| {rate:0.2f} files/s | ETA~{eta/60:0.1f} min  {_telemetry()}")

    if outf:
        outf.close()

    elapsed = time.time() - t0
    pct = (kept / total * 100.0) if total else 0.0
    print(f"\n{E['sum']} kept {kept}/{total} ({pct:0.1f}%) | elapsed {elapsed:0.1f}s | {total/max(elapsed,1e-6):0.2f} files/s")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
