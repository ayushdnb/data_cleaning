# scripts/synth_mark_synthetic.py
# ------------------------------------------------------------
# Mark metadata JSONL records as synthetic when they originate from
# raw_data/synthetic (or a custom directory name), or when signaled
# by fields/manifest. Loud, safe, streaming, and flexible.
#
# Examples:
#   python scripts\synth_mark_synthetic.py --in reports\metadata.jsonl
#   python scripts\synth_mark_synthetic.py --in "reports\*.jsonl" --out_dir reports\marked
#   python scripts\synth_mark_synthetic.py --in reports\metadata.jsonl --inplace
#   python scripts\synth_mark_synthetic.py --in reports\metadata.jsonl --manifest raw_data\synthetic\synth_manifest.jsonl
# ------------------------------------------------------------

from __future__ import annotations
import argparse, json, os, glob, time, shutil
from pathlib import Path
from typing import Dict, Set, Tuple, Iterable, List, Optional

# ---------- Emojis ----------
E = {
    "hdr": "🏷️",
    "ok": "✅",
    "warn": "⚠️",
    "err": "🛑",
    "scan": "🔎",
    "sum": "📊",
    "tele":"🧭",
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

# ---------- Inputs expansion ----------
def _expand_inputs(inp: str) -> List[Path]:
    p = Path(inp)
    if p.is_file():
        return [p]
    if p.is_dir():
        return sorted(Path(inp).glob("*.jsonl"))
    return [Path(x) for x in glob.glob(inp, recursive=True) if x.lower().endswith(".jsonl")]

# ---------- Manifest loader ----------
def _load_manifest(manifest_path: Optional[str]) -> Tuple[Set[str], Set[str], Set[str]]:
    """
    Returns (doc_ids, relpaths, filenames) from synth manifest (best-effort).
    """
    ids: Set[str] = set()
    rels: Set[str] = set()
    files: Set[str] = set()
    if not manifest_path:
        return ids, rels, files
    p = Path(manifest_path)
    if not p.exists():
        print(f"{E['warn']} manifest not found: {manifest_path}")
        return ids, rels, files
    count = 0
    with p.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            did = (rec.get("doc_id") or "").lower()
            rp = (rec.get("relpath") or "").replace("\\", "/").lower()
            fn = (rec.get("filename") or "").lower()
            if did: ids.add(did)
            if rp: rels.add(rp)
            if fn: files.add(fn)
            count += 1
    print(f"{E['ok']} loaded manifest entries: {count} (ids={len(ids)} rels={len(rels)})")
    return ids, rels, files

# ---------- Detection ----------
def _is_synth_path(rel: str, *, synth_dir: str) -> bool:
    if not rel:
        return False
    rel = rel.replace("\\", "/").lower()
    synth_dir = synth_dir.strip("/").lower()
    return f"/{synth_dir}/" in f"/{rel}/" or rel.startswith(f"{synth_dir}/")

def _detect_synthetic(rec: Dict, *, synth_dir: str, id_set: Set[str], rel_set: Set[str], file_set: Set[str]) -> bool:
    # Respect existing explicit True
    if rec.get("synthetic") is True:
        return True

    # Signals from fields
    source = str(rec.get("source", "")).lower()
    generator = str(rec.get("generator", "")).lower()
    pattern = str(rec.get("pattern", "")).lower()

    # Paths
    rel = (rec.get("relpath") or rec.get("path") or rec.get("filename") or "").replace("\\", "/")
    filename = (rec.get("filename") or "").lower()

    # Manifests/doc IDs
    did = str(rec.get("doc_id") or "").lower()

    # Heuristics
    if source == "synthetic":
        return True
    if generator and any(k in generator for k in ("llama", "mistral", "phi", "qwen", "mixtral", "gpt")):
        # only count as synthetic if path also hints or a pattern is present
        if pattern or _is_synth_path(rel, synth_dir=synth_dir):
            return True
    if pattern in {"play_scene","court_transcript","outline_to_prose","letter_diary","telegram","ending_repair","micro_play_scene"}:
        return True
    if _is_synth_path(rel, synth_dir=synth_dir):
        return True
    if did and did in id_set:
        return True
    rpl = rel.lower()
    if rpl and rpl in rel_set:
        return True
    if filename and filename in file_set:
        return True

    # Default: keep original value if present, else False
    return bool(rec.get("synthetic", False))

# ---------- Mark one file ----------
def _mark_file(inp: Path, out: Path, *, synth_dir: str, manifest: Tuple[Set[str], Set[str], Set[str]], print_every: int) -> Dict[str, int]:
    ids, rels, files = manifest
    stats = {
        "lines": 0,
        "written": 0,
        "marked_true": 0,
        "already_true": 0,
        "marked_false": 0,
        "errors": 0,
        "missing_path": 0,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with inp.open("r", encoding="utf-8", errors="ignore") as f, out.open("w", encoding="utf-8", newline="\n") as w:
        for i, line in enumerate(f, 1):
            stats["lines"] += 1
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                stats["errors"] += 1
                continue

            rel = (rec.get("relpath") or rec.get("filename") or "")
            if not rel:
                stats["missing_path"] += 1

            was = bool(rec.get("synthetic", False))
            is_synth = _detect_synthetic(rec, synth_dir=synth_dir, id_set=ids, rel_set=rels, file_set=files)

            rec["synthetic"] = bool(is_synth)
            if was and is_synth:
                stats["already_true"] += 1
            elif is_synth:
                stats["marked_true"] += 1
            else:
                stats["marked_false"] += 1

            w.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["written"] += 1

            if (i % max(1, print_every)) == 0:
                print(f"{E['scan']} {inp.name}: {i} lines | true+={stats['marked_true']} already={stats['already_true']} "
                      f"false={stats['marked_false']} err={stats['errors']}  {_telemetry()}", flush=True)

    return stats

# ---------- CLI ----------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Augment metadata JSONL records to include synthetic=True when originating from synthetic sources.")
    ap.add_argument("--in", dest="inp", default="reports/metadata.jsonl", help="JSONL file | folder | glob (supports **)")
    ap.add_argument("--out", dest="out", default="", help="Output JSONL file (single input only)")
    ap.add_argument("--out_dir", default="", help="Output directory for multiple inputs; default: alongside input as *_marked.jsonl")
    ap.add_argument("--inplace", action="store_true", help="Write in place (creates a .tmp then replaces)")
    ap.add_argument("--synth_dir", default="raw_data/synthetic", help="Directory segment that denotes synthetic origin")
    ap.add_argument("--manifest", default="", help="Optional synth_manifest.jsonl to aid marking")
    ap.add_argument("--print_every", type=int, default=20000, help="Heartbeat every N lines")
    args = ap.parse_args(argv)

    inputs = _expand_inputs(args.inp)
    if not inputs:
        print(f"{E['err']} no input files match: {args.inp}")
        return 2

    if args.out and (len(inputs) != 1) and not args.out_dir and not args.inplace:
        print(f"{E['err']} --out is only valid with a single --in file (or use --out_dir / --inplace).")
        return 2

    # Normalize synth_dir to last segment name for path detection
    synth_segment = Path(args.synth_dir).parts[-1] if args.synth_dir else "synthetic"

    manifest = _load_manifest(args.manifest)

    total_stats = {
        "files": 0, "lines": 0, "written": 0,
        "marked_true": 0, "already_true": 0, "marked_false": 0,
        "errors": 0, "missing_path": 0,
    }

    print(f"{E['hdr']} Marking synthetic | inputs={len(inputs)} | synth_dir='{synth_segment}' | inplace={args.inplace} "
          f"| out={args.out or args.out_dir or '(auto)'}")
    print(_telemetry())

    for inp in inputs:
        total_stats["files"] += 1
        if args.inplace:
            tmp = inp.with_suffix(inp.suffix + ".tmp")
            stats = _mark_file(inp, tmp, synth_dir=synth_segment, manifest=manifest, print_every=args.print_every)
            # atomic-ish replace
            backup = inp.with_suffix(inp.suffix + ".bak")
            try:
                if backup.exists():
                    backup.unlink()
                inp.replace(backup)
                tmp.replace(inp)
                try:
                    backup.unlink()
                except Exception:
                    pass
                print(f"{E['ok']} {inp.name}: in-place updated")
            except Exception as e:
                print(f"{E['err']} failed to replace in-place for {inp}: {e}")
        else:
            if args.out and len(inputs) == 1:
                outp = Path(args.out)
            else:
                out_dir = Path(args.out_dir) if args.out_dir else inp.parent
                out_dir.mkdir(parents=True, exist_ok=True)
                outp = out_dir / (inp.stem + "_marked.jsonl")
            stats = _mark_file(inp, outp, synth_dir=synth_segment, manifest=manifest, print_every=args.print_every)
            print(f"{E['ok']} {inp.name}: wrote → {outp.name}")

        for k, v in stats.items():
            total_stats[k] = total_stats.get(k, 0) + v

    print(f"\n{E['sum']} files={total_stats['files']} lines={total_stats['lines']} written={total_stats['written']} "
          f"| synthetic set true: {total_stats['marked_true']} (+ {total_stats['already_true']} already true) "
          f"| false: {total_stats['marked_false']} | errors={total_stats['errors']} | missing_path={total_stats['missing_path']}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
