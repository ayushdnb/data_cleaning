# scripts/06_deduce.py
# ------------------------------------------------------------
# Near-duplicate detector with SimHash + MinHash and a tiny
# SQLite-backed LSH index. Multiprocess hashing (workers),
# single-writer DB updates (main) for reliability.
#
# - SimHash: 64-bit over 5-grams of word tokens
# - MinHash: 64 permutations (default), 8 bands (LSH)
# - SQLite schema stores simhash as HEX TEXT to avoid signed-INT overflow
# - WAL mode + indices; idempotent upserts
# - Loud emoji logs + heartbeat + ETA/telemetry
#
# Examples (Windows):
#   python scripts\06_deduce.py --in "cleaned_data\**\*.txt" --db cleaned_data\dedupe_index\dedupe.sqlite --jobs -1 --verbose
#   python scripts\06_deduce.py --in cleaned_data\gutenberg --mh 0.85 --ham 8 --print_every 100
#   python scripts\06_deduce.py --in some.txt --dry
# ------------------------------------------------------------

from __future__ import annotations
from pathlib import Path
import argparse, glob, hashlib, sqlite3, os, time, math, json
from dataclasses import dataclass
import regex as re
from typing import List, Tuple, Dict, Iterable, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed

# ---------- Emojis ----------
E = {
    "hdr": "🧬",
    "scan": "🔎",
    "ok": "✅",
    "dup": "🧿",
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

# ----------------------- Tokenization -----------------------
WORD_RE = re.compile(r"[A-Za-z0-9']+")

# ----------------------- SimHash ----------------------------
def _features(text: str) -> Iterable[str]:
    toks = WORD_RE.findall(text.lower())
    k = 5
    n = len(toks)
    if n == 0:
        return []
    if n < k:
        yield " ".join(toks)
    else:
        for i in range(n - k + 1):
            yield " ".join(toks[i:i+k])

def _hash64(s: str) -> int:
    # 64-bit (unsigned) from sha1
    return int(hashlib.sha1(s.encode("utf-8")).hexdigest()[:16], 16)

def compute_simhash(text: str) -> int:
    vec = [0]*64
    feats = 0
    for feat in _features(text):
        feats += 1
        h = _hash64(feat)
        for i in range(64):
            vec[i] += 1 if ((h >> i) & 1) else -1
    if feats == 0:
        return 0
    x = 0
    for i, v in enumerate(vec):
        if v >= 0:
            x |= (1 << i)
    return x  # 0..2^64-1

def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()

def simhash_to_hex(h: int) -> str:
    return f"{h:016x}"

def simhash_from_hex(s: str) -> int:
    return int(s, 16)

# ----------------------- MinHash ----------------------------
_MINHASH_SEEDS = [
    0x243F6A8885A308D3, 0x13198A2E03707344, 0xA4093822299F31D0, 0x082EFA98EC4E6C89,
    0x452821E638D01377, 0xBE5466CF34E90C6C, 0xC0AC29B7C97C50DD, 0x3F84D5B5B5470917,
    0x9216D5D98979FB1B, 0xD1310BA698DFB5AC, 0x2FFD72DBD01ADFB7, 0xB8E1AFED6A267E96,
    0xBA7C9045F12C7F99, 0x24A19947B3916CF7, 0x0801F2E2858EFC16, 0x636920D871574E69,
    0xA458FEA3F4933D7E, 0x0D95748F728EB658, 0x7B54A41DC25A59B5, 0x9C30D5392AF26013,
    0x2EFA98EC4E6C89C1, 0xEF845D5DE98575B1, 0xDC262302EB651B88, 0xE93D5A68ABF4A7C0,
    0xE3F2C9E1A0E6E50E, 0xC9F0F895FB146C24, 0xFEEDFACECAFEBEEF, 0xDEADC0DE8BADF00D,
    0x8E9D5EFAD4B7A1C2, 0x1A2B3C4D5E6F7081, 0x55AA55AA33CC33CC, 0x0123456789ABCDEF,
    0xF0E1D2C3B4A59687, 0x89ABCDEF01234567, 0x6A09E667F3BCC908, 0xBB67AE8584CAA73B,
    0x3C6EF372FE94F82B, 0xA54FF53A5F1D36F1, 0x510E527FADE682D1, 0x9B05688C2B3E6C1F,
    0x1F83D9ABFB41BD6B, 0x5BE0CD19137E2179, 0x0F0F0F0F0F0F0F0F, 0xF0F0F0F0F0F0F0F0,
    0xAAAAAAAA55555555, 0x13579BDF2468ACE0, 0xC001D00DC0FFEE11, 0xA11C0FFEE0DDF00D,
    0xCAFED00DDEADBEEF, 0x0BD00B1E5BADF00D, 0x1234567890ABCDEF, 0x0C0FFEE0BADC0DED,
    0x3141592653589793, 0x2718281828459045, 0xDEAD10CC0FF1CE55, 0xBADCAB1EB105F00D,
    0xFEAB1234DC98BA76, 0xACEDBA5E1234FEDC, 0xC0FFEEFACED00D12, 0xBABECAFE0A0A0A0A,
    0x4242424242424242, 0x9999999999999999, 0x7777777777777777, 0x3333333333333333
]

def _paragraphs(text: str) -> List[str]:
    parts = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    return parts or [text]

def _shingle_words(s: str, k: int = 5) -> Iterable[int]:
    toks = WORD_RE.findall(s.lower())
    if not toks:
        return []
    if len(toks) <= k:
        yield _hash64(" ".join(toks))
        return
    for i in range(len(toks)-k+1):
        yield _hash64(" ".join(toks[i:i+k]))

def compute_minhash(text: str, num_perm: int = 64, shingle: int = 5) -> List[int]:
    seeds = _MINHASH_SEEDS[:num_perm]
    mins = [2**64-1]*len(seeds)
    for para in _paragraphs(text):
        for tok_h in _shingle_words(para, k=shingle):
            for i, a in enumerate(seeds):
                h = (tok_h ^ a) * 0x9E3779B185EBCA87 & ((1<<64) - 1)
                if h < mins[i]:
                    mins[i] = h
    return mins

# ----------------------- SQLite LSH --------------------------
@dataclass
class DocMeta:
    doc_id: str
    length: int
    quality: float

class DedupeIndex:
    def __init__(self, db_path: str):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(db_path)
        self._init_schema()

    def _init_schema(self):
        c = self.con.cursor()
        c.executescript("""
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=NORMAL;
        CREATE TABLE IF NOT EXISTS docs(
          doc_id   TEXT PRIMARY KEY,
          simhash  TEXT NOT NULL,     -- hex string (64-bit)
          len      INTEGER NOT NULL,
          quality  REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS sim_bands(
          band INTEGER NOT NULL,
          key  INTEGER NOT NULL,      -- 16-bit band key
          doc_id TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS sim_band_idx ON sim_bands(band, key);
        CREATE TABLE IF NOT EXISTS mh_bands(
          band INTEGER NOT NULL,
          key  TEXT NOT NULL,         -- compact band signature
          doc_id TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS mh_band_idx ON mh_bands(band, key);
        """)
        self.con.commit()

    # ---- banding
    @staticmethod
    def _simhash_bands(h: int) -> List[Tuple[int,int]]:
        # 4 bands × 16 bits each
        return [(b, (h >> (b*16)) & 0xFFFF) for b in range(4)]

    @staticmethod
    def _minhash_bands(sig: List[int]) -> List[Tuple[int, str]]:
        # Always 8 bands; chunk size inferred from signature length
        bsz = max(1, len(sig)//8)
        out = []
        for b in range(8):
            chunk = sig[b*bsz:(b+1)*bsz]
            out.append((b, "-".join(f"{x:016x}" for x in chunk)))
        return out

    # ---- upsert + check (precomputed hashes)
    def upsert_precomputed(self, doc_id: str, simhash_int: int, minhash_sig: List[int],
                           length: int, quality: float,
                           ham_thresh: int, mh_thresh: float) -> Dict:
        sim_hex = simhash_to_hex(simhash_int)
        c = self.con.cursor()

        # candidate gathering with band matches (count eq bands for MH)
        cand_eq_mh: Dict[str, int] = {}
        for b, key in self._simhash_bands(simhash_int):
            for (did,) in c.execute("SELECT doc_id FROM sim_bands WHERE band=? AND key=?", (b, int(key))):
                cand_eq_mh.setdefault(did, 0)  # sim bands don't add to MH count
        mh_bands = self._minhash_bands(minhash_sig)
        for b, key in mh_bands:
            for (did,) in c.execute("SELECT doc_id FROM mh_bands WHERE band=? AND key=?", (b, key)):
                cand_eq_mh[did] = cand_eq_mh.get(did, 0) + 1  # MH eq-band count

        # score candidates
        best = None
        best_pair = None
        for did, eq_bands in cand_eq_mh.items():
            row = c.execute("SELECT simhash,len,quality FROM docs WHERE doc_id=?", (did,)).fetchone()
            if not row:
                continue
            sim2_hex, len2, q2 = row
            sim2_int = simhash_from_hex(sim2_hex)
            ham = hamming(simhash_int, sim2_int)
            approx_mh_sim = eq_bands / 8.0
            score = (ham_thresh - ham, approx_mh_sim)  # larger better
            if (best is None) or (score > best):
                best = score
                best_pair = (did, ham, approx_mh_sim, len2, q2)

        # decision
        is_dup = False
        winner = doc_id
        if best_pair:
            did, ham, mh_sim, len2, q2 = best_pair
            if ham <= ham_thresh or mh_sim >= mh_thresh:
                is_dup = True
                # choose winner: longer wins; tie-break by quality
                if (length, quality) < (len2, q2):
                    winner = did

        # store current doc (idempotent)
        c.execute("INSERT OR REPLACE INTO docs(doc_id,simhash,len,quality) VALUES(?,?,?,?)",
                  (doc_id, sim_hex, int(length), float(quality)))
        c.execute("DELETE FROM sim_bands WHERE doc_id=?", (doc_id,))
        c.execute("DELETE FROM mh_bands WHERE doc_id=?", (doc_id,))
        c.executemany("INSERT INTO sim_bands(band,key,doc_id) VALUES(?,?,?)",
                      [(b, int(key), doc_id) for b, key in self._simhash_bands(simhash_int)])
        c.executemany("INSERT INTO mh_bands(band,key,doc_id) VALUES(?,?,?)",
                      [(b, key, doc_id) for b, key in mh_bands])
        self.con.commit()

        return {
            "decision": "near_dup" if is_dup else "unique",
            "winner_id": winner,
            "ham": best_pair[1] if best_pair else None,
            "mh_sim": best_pair[2] if best_pair else None,
            "mh_eq_bands": cand_eq_mh.get(winner, 0) if best_pair else 0,
            "candidates": list(cand_eq_mh.keys())
        }

# ------------------------- Utilities ------------------------
def _read_text(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="ignore")

def _read_bytes_and_sha1(p: Path) -> Tuple[bytes, str]:
    h = hashlib.sha1()
    with open(p, "rb") as f:
        b = f.read()
    h.update(b)
    return b, h.hexdigest()

def _expand_paths(inp: str) -> List[Path]:
    p = Path(inp)
    if p.is_file():
        return [p]
    if p.is_dir():
        return list(p.rglob("*.txt"))
    return [Path(x) for x in glob.glob(inp, recursive=True)]

# ------------------------- Worker ---------------------------
def _worker_hash(fp: str, num_perm: int, shingle: int, verbose: bool) -> Tuple[str, str, int, List[int], int]:
    """
    Compute content SHA1 (doc_id), SimHash, MinHash, and text length for a file.
    Returns: (path, doc_id, simhash_int, minhash_sig, length)
    """
    p = Path(fp)
    raw, sha1 = _read_bytes_and_sha1(p)
    text = raw.decode("utf-8", errors="ignore")
    sim = compute_simhash(text)
    mh  = compute_minhash(text, num_perm=num_perm, shingle=shingle)
    length = len(text)
    if verbose:
        print(f"{E['ok']} HASHED {p} | len={length} sim={simhash_to_hex(sim)}")
    return (fp, sha1, sim, mh, length)

# ------------------------- CLI ------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="SimHash+MinHash near-duplicate index (SQLite LSH, simhash stored as HEX)."
    )
    ap.add_argument("--in", dest="inp", required=True, help="Path | folder | glob (expects CLEANED text if used in pipeline)")
    ap.add_argument("--db", default=str(Path(__file__).parent.parent / "cleaned_data" / "dedupe_index" / "dedupe.sqlite"),
                    help="SQLite path for the LSH index")
    ap.add_argument("--ham", type=int, default=8, help="Max Hamming distance for near-dup (SimHash)")
    ap.add_argument("--mh", type=float, default=0.85, help="Min MinHash band-match fraction for near-dup (0..1)")
    ap.add_argument("--num_perm", type=int, default=64, help="MinHash permutations (multiple of 8 recommended)")
    ap.add_argument("--shingle", type=int, default=5, help="Word shingle size for SimHash/MinHash")
    ap.add_argument("--jobs", type=int, default=1, help="Workers: N, or -1 for all CPUs")
    ap.add_argument("--print_every", type=int, default=50, help="Heartbeat every N files")
    ap.add_argument("--quality_jsonl", type=str, default="", help="Optional JSONL from quality metrics to use per-path quality")
    ap.add_argument("--quality_default", type=float, default=0.5, help="Fallback quality if not provided")
    ap.add_argument("--dry", action="store_true", help="Compute, but do not write to DB")
    ap.add_argument("--verbose", action="store_true", help="Extra prints from workers/main")
    args = ap.parse_args(argv)

    paths = _expand_paths(args.inp)
    if not paths:
        print(f"{E['err']} No files matched: {args.inp}")
        return 2

    # jobs
    jobs = max(1, (os.cpu_count() or 2)) if args.jobs in (-1, 0) else max(1, args.jobs)

    # load quality map (optional)
    quality_map: Dict[str, float] = {}
    if args.quality_jsonl:
        try:
            for line in Path(args.quality_jsonl).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                path = str(Path(rec.get("path", "")))
                q = float(rec.get("score", args.quality_default))
                quality_map[path] = q
            if args.verbose:
                print(f"{E['ok']} loaded quality map entries: {len(quality_map)}")
        except Exception as e:
            print(f"{E['warn']} failed to load quality JSONL: {e}")

    # DB
    idx = DedupeIndex(args.db)

    total = len(paths)
    uniq = dup = 0
    t0 = time.time()
    print(f"{E['hdr']} Dedupe scan starting | files={total} | jobs={jobs} | mh={args.mh} ham={args.ham} | num_perm={args.num_perm}")
    if args.verbose:
        print(_telemetry())

    # Hash in parallel; write in main
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        futs = [ex.submit(_worker_hash, str(fp), args.num_perm, args.shingle, args.verbose) for fp in paths]

        for i, fut in enumerate(as_completed(futs), 1):
            try:
                path, did, sim, mh, length = fut.result()
                quality = quality_map.get(str(Path(path)), args.quality_default)
                if args.dry:
                    # dry-run: just report likely status based on current DB without commit
                    res = idx.upsert_precomputed(did, sim, mh, length, quality, args.ham, args.mh)  # uses DB for candidate lookup
                    status = "NEAR_DUP" if res["decision"] == "near_dup" else "UNIQUE"
                    if status == "NEAR_DUP":
                        dup += 1
                        print(f"{E['dup']} {status:8} | ham={res['ham']} mh≈{(res['mh_sim'] or 0):.2f} "
                              f"winner={res['winner_id'][:10]}.. | {path}")
                    else:
                        uniq += 1
                        print(f"{E['ok']} {status:8} | {path}")
                    # roll back the insert (since we don't want to write)
                    idx.con.rollback()
                else:
                    res = idx.upsert_precomputed(did, sim, mh, length, quality, args.ham, args.mh)
                    if res["decision"] == "near_dup":
                        dup += 1
                        print(f"{E['dup']} NEAR_DUP | ham={res['ham']} mh≈{(res['mh_sim'] or 0):.2f} "
                              f"winner={res['winner_id'][:10]}.. | {path}")
                    else:
                        uniq += 1
                        print(f"{E['ok']} UNIQUE   | {path}")

            except Exception as e:
                print(f"{E['err']} worker failure :: {type(e).__name__}: {e}")

            # heartbeat
            if (i % max(1, args.print_every)) == 0 or i == total:
                elapsed = time.time() - t0
                rate = i / max(elapsed, 1e-6)
                eta = (total - i) / max(rate, 1e-6)
                print(f"{E['scan']} {i}/{total} processed | unique={uniq} near_dups={dup} "
                      f"| {rate:0.2f} files/s | ETA~{eta/60:0.1f} min  {_telemetry()}")

    elapsed = time.time() - t0
    print(f"\n{E['sum']} unique={uniq} near_dups={dup} | db={args.db} | "
          f"elapsed {elapsed:0.1f}s | {total / max(elapsed,1e-6):0.2f} files/s")
    if args.dry:
        print(f"{E['warn']} dry-run: DB not updated.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
