# scripts/run_full_pipeline.py
# ------------------------------------------------------------
# End-to-end data cleaning orchestrator (LOUD + PARALLEL).
# Stages per file (in worker):
#   01 normalize -> 03 language -> 04 safety -> 05 quality (+structure, metrics, score)
# Then (in main, single-writer):
#   06 dedupe (SQLite via upsert_precomputed) -> 07 metadata -> write outputs
#
# Outputs:
#   - cleaned_data/text/<...>.txt
#   - reports/manifest.jsonl   (all decisions / drops / errors)
#   - reports/metadata.jsonl   (kept only)
#   - reports/summary.csv      (rollup counters)
#
# Resumable: skips files already in manifest (unless --force).
# Heartbeat: ETA, rate, and optional telemetry so it never feels stuck.
# Windows-friendly.
# ------------------------------------------------------------

from __future__ import annotations
from pathlib import Path
import argparse, json, csv, hashlib, sys, time, os, traceback
from typing import Tuple, Dict, Any, List, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed

# ---------- Emojis ----------
E = {
    "hdr": "🧹",
    "step": "⚙️",
    "ok": "✅",
    "drop": "🗑️",
    "dup": "🧿",
    "warn": "⚠️",
    "err": "🛑",
    "scan": "🔎",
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

# -------- dynamic imports from sibling scripts ----------
import importlib.util as _ilu
BASE = Path(__file__).parent
ROOT = BASE.parent  # repo root (where raw_data/, cleaned_data/, reports/ live)

def _load(name, file):
    spec = _ilu.spec_from_file_location(name, str(file))
    mod = _ilu.module_from_spec(spec)
    sys.modules[name] = mod  # register before exec
    spec.loader.exec_module(mod)
    return mod

# Load tools
_01 = _load("scripts01", BASE / "01_normalize_unicode.py")
_03 = _load("scripts03", BASE / "03_language_filter.py")
_04 = _load("scripts04", BASE / "04_safety_skim.py")
_05 = _load("scripts05", BASE / "05_quality_metrics.py")
_06 = _load("scripts06", BASE / "06_deduce.py")
_07 = _load("scripts07", BASE / "07_metadata_tagging.py")

normalize_text   = _01.normalize_text
is_english       = _03.is_english
redact           = _04.redact
cheap_metrics    = _05.cheap_metrics
detect_structure = _05.detect_structure
quality_score    = _05.quality_score
decision_stage   = _05.decision

# From upgraded 06_deduce.py
DedupeIndex      = _06.DedupeIndex
compute_simhash  = _06.compute_simhash
compute_minhash  = _06.compute_minhash

tag_metadata     = _07.tag_metadata

# ------------------------ helpers -------------------------
def sha1_bytes_of_file(p: Path) -> str:
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def read_manifest_ids(manifest_path: Path) -> set[str]:
    ids = set()
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    did = rec.get("doc_id")
                    if did:
                        ids.add(did)
                except Exception:
                    continue
    return ids

def ensure_parents(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)

def rel_under_root(p: Path, root: Path) -> Path:
    try:
        return p.relative_to(root)
    except ValueError:
        return Path(p.name)

def human_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h: return f"{h}h {m}m {s}s"
    if m: return f"{m}m {s}s"
    return f"{s}s"

def eta(done: int, total: int, start: float) -> str:
    if done <= 0: return "?"
    rate = (time.time() - start) / done
    remain = max(0.0, (total - done) * rate)
    return human_time(remain)

# ------------------------ worker --------------------------
def _worker_process_file(
    fp: str,
    doc_id: str,
    strict_lid: float,
    verbose: bool,
) -> Tuple[str, Dict[str, Any]]:
    """
    Returns (status, payload):
      status in {"lid_drop","quality_drop","ok","error"}
      payload contains fields depending on status.
    """
    path = Path(fp)
    tag = f"{path.name}"
    try:
        raw = path.read_bytes()

        # 01 normalize
        t1 = time.time()
        norm = normalize_text(raw)
        if verbose:
            print(f"{E['step']} [{tag}] 01 normalize {human_time(time.time()-t1)}", flush=True)

        # 03 language id
        t1 = time.time()
        keep_lang, p_en, _ = is_english(norm, strict=strict_lid)
        if verbose:
            print(f"{E['step']} [{tag}] 03 language keep={keep_lang} p_en={p_en:.3f} {human_time(time.time()-t1)}", flush=True)
        if not keep_lang:
            return "lid_drop", {"doc_id": doc_id, "p_en": float(round(p_en, 3))}

        # 04 safety skim
        t1 = time.time()
        cleaned, skim_stats = redact(norm)
        if verbose:
            hits = sum(v for k, v in skim_stats.items() if k.startswith("redact_"))
            print(f"{E['step']} [{tag}] 04 safety redactions={hits} {human_time(time.time()-t1)}", flush=True)

        # 05 quality
        t1 = time.time()
        m = cheap_metrics(cleaned)
        struct = detect_structure(cleaned)
        q = quality_score(m, struct)
        dec = decision_stage(m, q, struct)
        if verbose:
            print(f"{E['step']} [{tag}] 05 quality struct={struct} score={q:.3f} decision={dec} {human_time(time.time()-t1)}", flush=True)
        if dec == "drop":
            return "quality_drop", {
                "doc_id": doc_id, "metrics": m, "structure": struct, "score": float(round(q, 3))
            }

        # Precompute hashes for single-writer dedupe in main
        t1 = time.time()
        sim_int = compute_simhash(cleaned)
        mh_sig  = compute_minhash(cleaned, num_perm=64, shingle=5)
        if verbose:
            print(f"{E['step']} [{tag}] 06 hash simhash+minhash {human_time(time.time()-t1)}", flush=True)

        # Metadata (cheap) – do it here to avoid re-reading
        meta = tag_metadata(path, cleaned)

        return "ok", {
            "doc_id": doc_id,
            "p_en": float(round(p_en, 3)),
            "skim": skim_stats,
            "metrics": m,
            "structure": meta["structure"],
            "quality": float(round(q, 3)),
            "decision": dec,
            "meta": meta,
            "cleaned": cleaned,
            "simhash": sim_int,
            "minhash": mh_sig,
        }

    except Exception as e:
        return "error", {"doc_id": doc_id, "error": f"{type(e).__name__}: {e}"}

# ------------------------ main ----------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run full data cleaning pipeline (parallel + very verbose).")
    ap.add_argument("--in_root",  default=str(ROOT / "raw_data"), help="Folder to crawl for *.txt")
    ap.add_argument("--out_root", default=str(ROOT / "cleaned_data" / "text"), help="Output root for cleaned *.txt")
    ap.add_argument("--manifest", default=str(ROOT / "reports" / "manifest.jsonl"), help="Manifest JSONL path")
    ap.add_argument("--metadata", default=str(ROOT / "reports" / "metadata.jsonl"), help="Metadata JSONL (kept only)")
    ap.add_argument("--dedb",     default=str(ROOT / "cleaned_data" / "dedupe_index" / "dedupe.sqlite"), help="SQLite for near-dup index")
    ap.add_argument("--strict_lid", type=float, default=0.95, help="Min English confidence")
    ap.add_argument("--force", action="store_true", help="Process even if doc_id already in manifest")
    ap.add_argument("--max_files", type=int, default=0, help="Process at most N files (0 = all)")
    ap.add_argument("--jobs", type=int, default=1, help="Workers: N, or -1 for all CPUs")
    ap.add_argument("--print_every", type=int, default=50, help="Heartbeat every N files")
    ap.add_argument("--verbose", action="store_true", help="Workers print per-step lines")
    args = ap.parse_args(argv)

    in_root  = Path(args.in_root)
    out_root = Path(args.out_root); ensure_parents(out_root)
    manifest = Path(args.manifest); ensure_parents(manifest)
    metadata = Path(args.metadata); ensure_parents(metadata)

    # Discover files
    all_files = list(in_root.rglob("*.txt"))
    if args.max_files > 0:
        all_files = all_files[:args.max_files]
    total = len(all_files)
    if total == 0:
        print(f"{E['warn']} [EXIT] No files under {in_root}")
        return 0

    # Resume set
    seen_ids: set[str] = set()
    if not args.force:
        seen_ids = read_manifest_ids(manifest)

    # Precompute doc_ids to skip early (cheap SHA1 pass)
    todo: List[Tuple[str, str]] = []  # (path, doc_id)
    for fp in all_files:
        did = sha1_bytes_of_file(fp)
        if not args.force and did in seen_ids:
            continue
        todo.append((str(fp), did))

    if not todo:
        print(f"{E['ok']} Nothing to do (all {total} already in manifest).")
        return 0

    total = len(todo)
    jobs = max(1, (os.cpu_count() or 2)) if args.jobs in (-1, 0) else max(1, args.jobs)

    print(f"{E['hdr']} PIPELINE | files={total} | jobs={jobs} | in={in_root} | out={out_root}")
    print(_telemetry())

    idx = DedupeIndex(args.dedb)  # single writer

    # Open outputs once
    mf = manifest.open("a", encoding="utf-8", newline="\n")
    md = metadata.open("a", encoding="utf-8", newline="\n")

    kept = dropped = dups = errors = 0
    t0 = time.time()

    # --- helper: fix relpath safely (handles absolute paths from metadata) ---
    def _safe_relpath(meta: Dict[str, Any], in_root: Path) -> Path:
        """
        Derive a safe relative path for output, regardless of what metadata.relpath contains.
        Preference order:
          1) slice after anchor segment in {raw_data, cleaned_data, normalized_data}
          2) relative to in_root
          3) fallback: source/collection/filename
          4) last resort: filename only
        """
        rel = Path(str(meta.get("relpath", meta.get("filename", "")) or ""))
        if rel and rel.is_absolute():
            parts = list(rel.parts)
            anchors = {"raw_data", "cleaned_data", "normalized_data"}
            for a in anchors:
                if a in parts:
                    idx = parts.index(a)
                    rest = parts[idx+1:]
                    if rest:
                        rel = Path(*rest)
                    else:
                        rel = Path(rel.name)
                    break
            else:
                # try relative to in_root
                try:
                    rel = rel.relative_to(in_root)
                except Exception:
                    pass

        if not rel or rel.is_absolute():
            # construct from metadata pieces
            src = str(meta.get("source", "") or "")
            coll = str(meta.get("collection,","")) if "collection," in meta else str(meta.get("collection","") or "")
            fn = str(meta.get("filename", "") or "")
            parts = [p for p in [src, coll, fn] if p]
            rel = Path(*parts) if parts else Path(fn or "unknown.txt")

        # normalize (drop empties) and ensure not absolute
        rel = Path(*[p for p in rel.parts if p])
        if rel.is_absolute():  # belt-and-suspenders
            rel = Path(rel.name)
        return rel

    try:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            futs = [
                ex.submit(_worker_process_file, fp, did, args.strict_lid, args.verbose)
                for (fp, did) in todo
            ]

            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    status, payload = fut.result()

                    if status == "lid_drop":
                        dropped += 1
                        mf.write(json.dumps({
                            "doc_id": payload["doc_id"], "stage": "lid_drop", "p_en": payload["p_en"]
                        }) + "\n")
                    elif status == "quality_drop":
                        dropped += 1
                        mf.write(json.dumps({
                            "doc_id": payload["doc_id"], "stage": "quality_drop",
                            "metrics": payload["metrics"], "structure": payload["structure"], "score": payload["score"]
                        }, ensure_ascii=False) + "\n")
                    elif status == "ok":
                        # 06 dedupe in main (single writer)
                        dres = idx.upsert_precomputed(
                            doc_id=payload["doc_id"],
                            simhash_int=payload["simhash"],
                            minhash_sig=payload["minhash"],
                            length=len(payload["cleaned"]),
                            quality=payload["quality"],
                            ham_thresh=8,
                            mh_thresh=0.85,
                        )
                        if dres["decision"] == "near_dup" and dres["winner_id"] != payload["doc_id"]:
                            dups += 1
                            mf.write(json.dumps({
                                "doc_id": payload["doc_id"],
                                "stage": "dedupe_drop",
                                "ham": dres["ham"], "mh_sim": dres["mh_sim"],
                                "winner_id": dres["winner_id"]
                            }) + "\n")
                        else:
                            # ---- FIXED: build a SAFE relative path before joining with out_root ----
                            meta = payload["meta"]
                            rel = _safe_relpath(meta, in_root)
                            out_fp = out_root / rel
                            ensure_parents(out_fp)
                            out_fp.write_text(payload["cleaned"], encoding="utf-8", newline="\n")

                            # manifest (kept)
                            mf.write(json.dumps({
                                "doc_id": payload["doc_id"],
                                "out_path": str(out_fp),
                                "lang_p": payload["p_en"],
                                "skim": payload["skim"],
                                "metrics": payload["metrics"],
                                "structure": payload["structure"],
                                "quality": payload["quality"],
                                "decision": payload["decision"],
                                "meta": payload["meta"],
                            }, ensure_ascii=False) + "\n")

                            # metadata (kept only)
                            md.write(json.dumps(payload["meta"], ensure_ascii=False) + "\n")
                            kept += 1
                    else:  # error
                        errors += 1
                        mf.write(json.dumps({
                            "doc_id": payload.get("doc_id",""), "stage":"error", "error": payload.get("error","")
                        }) + "\n")

                except Exception as e:
                    errors += 1
                    print(f"{E['err']} worker failure :: {type(e).__name__}: {e}")
                    mf.write(json.dumps({"doc_id":"", "stage":"error", "error": str(e)}) + "\n")

                # heartbeat
                if (i % max(1, args.print_every)) == 0 or i == total:
                    elapsed = time.time() - t0
                    rate = i / max(elapsed, 1e-6)
                    print(f"{E['scan']} {i}/{total} processed | kept={kept} dropped={dropped} dups={dups} "
                          f"| {rate:0.2f} files/s | ETA~{eta(i, total, t0)}  {_telemetry()}")

    finally:
        mf.close()
        md.close()

    elapsed = time.time() - t0
    print(f"\n{E['sum']} elapsed={human_time(elapsed)} total={total} kept={kept} dropped={dropped} dups={dups} errors={errors}")

    # rollup CSV
    summary_csv = ROOT / "reports" / "summary.csv"
    ensure_parents(summary_csv)
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["total","kept","dropped","dups","errors","elapsed_sec"])
        w.writerow([total, kept, dropped, dups, errors, round(elapsed,2)])
    print(f"{E['ok']} OUT → {out_root}\n{E['ok']} MANIFEST → {manifest}\n{E['ok']} METADATA → {metadata}\n{E['ok']} SUMMARY CSV → {summary_csv}")

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
