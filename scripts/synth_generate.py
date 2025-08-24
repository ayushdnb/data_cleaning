# scripts/synth_generate.py
# ------------------------------------------------------------
# Generate targeted synthetic data via Ollama (llama3/mistral/etc.).
# - Patterns: play_scene, court_transcript, outline_to_prose, letter_diary,
#             telegram, ending_repair, micro_play_scene
# - Seeds: one per line in a .txt file (or a folder of .txt seeds)
# - Parallel workers call Ollama; main process writes files + manifest
# - Output: raw_data/synthetic/text/<pattern>_<sha1>.txt + synth_manifest.jsonl
# - Excessive printing, heartbeat, ETA, telemetry: ON
# ------------------------------------------------------------
from __future__ import annotations
import argparse, hashlib, json, os, random, re, subprocess, sys, time, glob
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed

# ---------- Emojis ----------
E = {
    "hdr": "🧪",
    "req": "📤",
    "ok":  "✅",
    "warn":"⚠️",
    "err": "🛑",
    "scan":"🔎",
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

DEF_OUT = Path("raw_data") / "synthetic"

PROMPTS = {
    "play_scene": (
        "### TASK: Classical stage-play scene\n"
        "### RULES\n"
        "- Heading EXACTLY: ACT <I/II/III>. SCENE <N>. <Location>\n"
        "- Dialogue tags ALL CAPS with colon (e.g., HAMLET:)\n"
        "- 12–18 total turns (count only speaker lines)\n"
        "- Include 1–2 bracketed stage directions like [A bell tolls.] as standalone lines\n"
        "- 600–800 words total; early-modern tone; consistent register; avoid modern slang and idioms\n"
        "- No meta-commentary, no analysis\n"
        "- Keep names to ≤4 speaking characters\n"
        "- Maintain temporal/place unity (one place, continuous time)\n"
        "### STYLE\n"
        "- Rhythm: varied sentence length, rhetorical balance, imagery; archaic but readable\n"
        "- Diction examples allowed: thither, anon, betimes, beseech; Avoid: cellphone, email, algorithm, meme\n"
        "### OUTPUT FORMAT\n"
        "BEGIN\n"
        "ACT <ROMAN>. SCENE <INTEGER>. <Location>\n"
        "<DIALOGUE + DIRECTIONS>\n"
        "END\n"
        "### SEED\n{seed}\n"
    ),
    "court_transcript": (
        "### TASK: Courtroom transcript\n"
        "### ROLES: Use only JUDGE:, PROSECUTOR:, DEFENSE:, WITNESS:\n"
        "### RULES\n"
        "- Each utterance ≤ 18 words\n"
        "- 350–600 words total\n"
        "- Use ‘Objection.’ and rulings ‘Sustained.’ or ‘Overruled.’ correctly and sparingly (≤ 6 total)\n"
        "- No narrator lines; no stage directions; no extra roles\n"
        "- Keep timeline coherent; testimony builds facts; avoid exposition dumps\n"
        "- No meta-commentary or analysis\n"
        "### OUTPUT FORMAT\n"
        "BEGIN\n"
        "<lines of transcript>\n"
        "END\n"
        "### CASE SEED\n{seed}\n"
        "### START TRANSCRIPT NOW\n"
    ),
    "outline_to_prose": (
        "### TASK: Expand outline → prose\n"
        "### RULES\n"
        "- 500–800 words; past tense; single close POV; free-indirect OK\n"
        "- Keep ALL beats; do not add new subplots or characters unless trivial connectors\n"
        "- No headings; pure narrative paragraphs; minimal dialogue tags\n"
        "- Avoid meta (‘this outline says’), avoid author notes\n"
        "- End with a natural cadence (not a teaser)\n"
        "### OUTPUT FORMAT\n"
        "BEGIN\n"
        "<prose>\n"
        "END\n"
        "### OUTLINE\n{seed}\n"
    ),
    "letter_diary": (
        "### TASK: Letter followed by next-day diary reply\n"
        "### RULES\n"
        "- Letter header EXACTLY: CITY, DD MON YYYY (e.g., LONDON, 14 OCT 1897)\n"
        "- Period-appropriate diction; no modern references\n"
        "- 400–700 words total (letter + diary)\n"
        "- Letter: salutation and sign-off required\n"
        "- Diary: dated the NEXT day; first-person; reflective\n"
        "- No meta-commentary\n"
        "### OUTPUT FORMAT\n"
        "BEGIN\n"
        "CITY, DD MON YYYY\n"
        "<Letter body>\n"
        "<Signature>\n"
        "---\n"
        "CITY, DD MON YYYY\n"
        "<Diary entry>\n"
        "END\n"
        "### TOPIC SEED\n{seed}\n"
    ),
    "telegram": (
        "### TASK: 1916-style cable exchange\n"
        "### RULES\n"
        "- Header lines required: FROM:, TO:, DATE:, ORIGIN:, PRIORITY:\n"
        "- Body lines terse; sentences end with ‘STOP’\n"
        "- 150–300 words total across the exchange\n"
        "- Include one explicit correction message and a final confirmation\n"
        "- Period-accurate abbreviations allowed; avoid modern tech language\n"
        "- No meta-commentary\n"
        "### OUTPUT FORMAT\n"
        "BEGIN\n"
        "FROM: <sender>\n"
        "TO: <recipient>\n"
        "DATE: <DD MON YYYY>\n"
        "ORIGIN: <city/ship>\n"
        "PRIORITY: <ROUTINE/URGENT/SECRET>\n"
        "<Body lines ending with STOP>\n"
        "---\n"
        "(correction message)\n"
        "---\n"
        "(final confirmation)\n"
        "END\n"
        "### SCENARIO SEED\n{seed}\n"
    ),
    "ending_repair": (
        "### TASK: Finish an interrupted scene (repair ending)\n"
        "### RULES\n"
        "- Continue EXACTLY from last line given; 250–500 words\n"
        "- Preserve tense, POV, and diction; no new characters; resolve immediate conflict\n"
        "- Keep tone consistent with the provided fragment; do not retcon facts\n"
        "- No meta-commentary; no headings unless already present\n"
        "### OUTPUT FORMAT\n"
        "BEGIN\n"
        "<continuation>\n"
        "END\n"
        "### SCENE (TRUNCATED)\n{seed}\n"
    ),
    "micro_play_scene": (
        "TASK: Early-modern stage scene. 12–15 turns. 550–700 words. "
        "Format: 'ACT <I/II/III>. SCENE <N>. <Location>' + ALL-CAPS speaker tags. "
        "1–2 [Stage direction] lines. No slang. No meta.\n"
        "BEGIN\n{seed}\nEND\n"
    ),
}

# ---------- Clean + IDs ----------
RE_BAD_CTRL = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")

def clean(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = RE_BAD_CTRL.sub("", s)
    if not s.endswith("\n"):
        s += "\n"
    return s

def sha1(s: str) -> str:
    h = hashlib.sha1(); h.update(s.encode("utf-8")); return h.hexdigest()

def words(s: str) -> int:
    return len(re.findall(r"\S+", s))

# ---------- Seeds ----------
def _iter_seed_files(path: Path) -> List[str]:
    if path.is_file():
        return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if path.is_dir():
        seeds: List[str] = []
        for fp in sorted(path.rglob("*.txt")):
            seeds.append(fp.read_text(encoding="utf-8", errors="ignore"))
        return seeds
    # allow glob string paths
    paths = [Path(x) for x in glob.glob(str(path), recursive=True)]
    if paths:
        out: List[str] = []
        for p in paths:
            if p.is_file():
                out.append(p.read_text(encoding="utf-8", errors="ignore"))
        return out
    raise FileNotFoundError(path)

# ---------- Ollama runner ----------
class OllamaGen:
    def __init__(self, model: str, retries: int = 2, backoff: float = 1.0):
        self.model = model
        self.retries = retries
        self.backoff = backoff

    def run(self, prompt: str, verbose: bool = True) -> str:
        last_err = None
        for attempt in range(1, self.retries + 2):
            try:
                if verbose:
                    print(f"{E['req']} [OLLAMA] attempt={attempt} model={self.model} prompt_len={len(prompt)}")
                # Note: we pass prompt as a single arg to avoid shell quoting issues
                proc = subprocess.run(
                    ["ollama", "run", self.model, prompt],
                    capture_output=True, text=True, check=True
                )
                out = proc.stdout.strip()
                if not out:
                    raise RuntimeError("empty output")
                return out
            except Exception as e:
                last_err = e
                print(f"{E['warn']} [OLLAMA] attempt {attempt} failed: {e}")
                time.sleep(self.backoff * attempt)
        raise RuntimeError(f"ollama failed after retries: {last_err}")

# ---------- Worker ----------
def _worker_generate(
    seed: str,
    pattern: str,
    model: str,
    retries: int,
    backoff: float,
    sleep: float,
    verbose: bool,
    seed_idx: int,
    rep_idx: int,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Returns (ok, payload_or_error)
    payload_on_ok = { 'out_text', 'prompt', 'seed_hash', 'seconds', 'pattern', 'model', 'seed_idx', 'rep_idx' }
    payload_on_err = { 'error', 'seed_hash', 'pattern', 'model', 'seed_idx', 'rep_idx' }
    """
    t0 = time.time()
    tmpl = PROMPTS[pattern]
    prompt = tmpl.format(seed=seed)
    gen = OllamaGen(model=model, retries=retries, backoff=backoff)
    try:
        out = gen.run(prompt, verbose=verbose)
        if sleep:
            time.sleep(sleep)
        out_text = clean(out)
        payload = {
            "out_text": out_text,
            "prompt": prompt,
            "seed_hash": sha1(seed)[:12],
            "seconds": round(time.time() - t0, 2),
            "pattern": pattern,
            "model": model,
            "seed_idx": seed_idx,
            "rep_idx": rep_idx,
            "words": words(out_text),
            "chars": len(out_text),
        }
        return True, payload
    except Exception as e:
        return False, {
            "error": f"{type(e).__name__}: {e}",
            "seed_hash": sha1(seed)[:12],
            "pattern": pattern,
            "model": model,
            "seed_idx": seed_idx,
            "rep_idx": rep_idx,
        }

# ---------- CLI ----------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Targeted synthetic generation via Ollama (very verbose, parallel).")
    ap.add_argument("--pattern", required=True, choices=sorted(PROMPTS.keys()))
    ap.add_argument("--seeds", required=True, help="Path to .txt (one seed per line), folder of .txts, or glob")
    ap.add_argument("--model", default="llama3:latest")
    ap.add_argument("--out_dir", default=str(DEF_OUT))
    ap.add_argument("--max_per_seed", type=int, default=1)
    ap.add_argument("--sleep", type=float, default=0.0, help="Sleep between attempts inside worker (seconds)")
    ap.add_argument("--xml_wrap", action="store_true", help="Wrap output with <doc> metadata (04_safety_skim will remove unless patched)")
    ap.add_argument("--tag_source", default="synthetic")
    ap.add_argument("--print_sample", action="store_true")
    ap.add_argument("--jobs", type=int, default=1, help="Workers: N, or -1 for all CPUs (mind VRAM/CPU limits)")
    ap.add_argument("--print_every", type=int, default=10, help="Heartbeat every N generations")
    ap.add_argument("--retries", type=int, default=2, help="Retries per generation")
    ap.add_argument("--backoff", type=float, default=1.0, help="Backoff multiplier between retries")
    ap.add_argument("--verbose", action="store_true", help="Per-request prints from workers")
    args = ap.parse_args(argv)

    out_root = Path(args.out_dir)
    text_dir = out_root / "text"
    text_dir.mkdir(parents=True, exist_ok=True)
    manifest_fp = out_root / "synth_manifest.jsonl"
    mf = manifest_fp.open("a", encoding="utf-8", newline="\n")

    # seeds
    seeds = _iter_seed_files(Path(args.seeds))
    total_seeds = len(seeds)
    if total_seeds == 0:
        print(f"{E['warn']} [EXIT] No seeds found.")
        return 0

    # jobs
    jobs = max(1, (os.cpu_count() or 2)) if args.jobs in (-1, 0) else max(1, args.jobs)

    print(f"{E['hdr']} SYNTH | model={args.model} pattern={args.pattern} seeds={total_seeds} max_per_seed={args.max_per_seed} jobs={jobs} out={text_dir}")
    if args.verbose:
        print(_telemetry())

    # plan tasks
    tasks: List[Tuple[int, int, str]] = []  # (seed_idx, rep_idx, seed)
    for i, seed in enumerate(seeds, 1):
        for rep in range(1, args.max_per_seed + 1):
            tasks.append((i, rep, seed))
    total_tasks = len(tasks)

    ok_count = 0
    err_count = 0
    t0 = time.time()

    # workers generate; main writes
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        futs = [
            ex.submit(
                _worker_generate,
                seed,
                args.pattern,
                args.model,
                args.retries,
                args.backoff,
                args.sleep,
                args.verbose,
                seed_idx,
                rep_idx,
            )
            for (seed_idx, rep_idx, seed) in tasks
        ]

        for i, fut in enumerate(as_completed(futs), 1):
            ok, payload = fut.result()
            if ok:
                out_text = payload["out_text"]
                prompt = payload["prompt"]

                # Optional XML wrapper
                if args.xml_wrap:
                    meta = {
                        "pattern": payload["pattern"],
                        "generator": payload["model"],
                        "source": args.tag_source,
                        "ts": int(time.time()),
                    }
                    header = " ".join(f'{k}="{v}"' for k, v in meta.items())
                    out_text = f"<doc {header}>\n<content>\n{out_text}</content>\n</doc>\n"

                doc_id = sha1(out_text + prompt)
                out_fp = text_dir / f"{args.pattern}_{doc_id}.txt"
                out_fp.write_text(out_text, encoding="utf-8", newline="\n")

                rec = {
                    "doc_id": doc_id,
                    "synthetic": True,
                    "pattern": payload["pattern"],
                    "generator": payload["model"],
                    "seed_hash": payload["seed_hash"],
                    "chars": len(out_text),
                    "words": words(out_text),
                    "seconds": payload["seconds"],
                    "seed_index": payload["seed_idx"],
                    "rep_index": payload["rep_idx"],
                    "relpath": str(out_fp.relative_to(out_root)).replace("\\", "/"),
                }
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n"); mf.flush()
                ok_count += 1

                tag = f"[{payload['seed_idx']}/{total_seeds} rep {payload['rep_idx']}]"
                print(f"{E['ok']} {tag} -> {out_fp.name} | {rec['words']}w/{rec['chars']}c | {rec['seconds']}s")
                if args.print_sample:
                    print("----- SAMPLE START -----\n" + out_text[:800] + "\n----- SAMPLE END -----")
            else:
                err_count += 1
                print(f"{E['err']} seed#{payload['seed_idx']} rep#{payload['rep_idx']} | {payload['error']}")

            # heartbeat
            if (i % max(1, args.print_every)) == 0 or i == total_tasks:
                elapsed = time.time() - t0
                rate = i / max(elapsed, 1e-6)
                eta = (total_tasks - i) / max(rate, 1e-6)
                print(f"{E['scan']} {i}/{total_tasks} generated | ok={ok_count} err={err_count} "
                      f"| {rate:0.2f} gens/s | ETA~{eta/60:0.1f} min  {_telemetry()}")

    mf.close()
    elapsed = time.time() - t0
    print(f"\n{E['sum']} DONE | generated={ok_count} failed={err_count} "
          f"| elapsed {elapsed:0.1f}s | { (ok_count+err_count) / max(elapsed,1e-6):0.2f} gens/s "
          f"| manifest={manifest_fp}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
