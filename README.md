# 🧹 Text Curation & Refining Pipeline  
_A fully automated, Windows-friendly data cleaning suite for Large Language Model (LLM) training._

---

## 🚀 Overview  
This repository provides a **modular, scalable, and reproducible pipeline** for preparing raw text corpora into **clean, safe, and quality-filtered datasets** ready for tokenization and model training.  

It is optimized for **Windows environments** (tested on RTX 3060 laptop GPU) and handles **tens of gigabytes of text data** without breaking.

---

## 📂 Pipeline Stages

| Stage | Script | Purpose | Key Features |
|--------|--------|----------|---------------|
| **1. Normalize** | `01_normalize_unicode.py` | Normalize encoding, punctuation, whitespace | Batch parallelization, tolerant decode, optional FTFY fix |
| **2. Language Filter** | `03_language_filter.py` | Keep English files only | fastText + LangID ensemble, manifests for kept/dropped |
| **3. Safety Skim** | `04_safety_skim.py` | Remove PII, secrets, HTML noise | Redaction with `<REDACTED:*>` tokens, optional JSONL stats |
| **4. Quality Metrics** | `05_quality_metrics.py` | Evaluate linguistic quality & structure | Streaming metrics, redaction-aware scoring, keep/downweight/drop decisions |
| **5. Orchestrator** | `pipeline_run.py` | One-command end-to-end run | Manages all steps with consistent logs and outputs |

---

## 🛠️ Key Features
- **Parallel, streaming architecture** → scales to 10GB+ corpora.
- **Reproducible manifests** → kept/dropped lists at every stage for auditing.
- **Redaction-aware quality filtering** → `<REDACTED:...>` tokens won’t cause false negatives.
- **Windows-native paths** → fully tested on `C:\` environments.
- **No accidental data pushes** → `.gitignore` keeps all raw/cleaned corpora out of version control.

---

## 🖥️ Requirements

| Component | Version | Notes |
|------------|---------|-------|
| **Python** | 3.10+ | Tested on Windows 11 |
| **Core libraries** | `regex`, `ftfy`, `langid`, `fasttext-wheel`, `psutil` | Install via `requirements.txt` |
| **Optional** | `fasttext` model `lid.176.ftz` | Place in `models/` directory for best language detection |

---

## ⚡ Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/ayushdnb/data_cleaning.git
cd data_cleaning
2. Install dependencies
bash
Copy
Edit
pip install -r requirements.txt
3. Place raw data
Organize your raw text under:

markdown
Copy
Edit
raw_data/
    gutenberg/
    wiki_source/
    ...
4. Run the pipeline
Using the orchestrator:
powershell
Copy
Edit
python pipeline_run.py --raw_glob "raw_data\\**\\*.txt" --workdir "C:\\Kishan\\Data refining"
Or step-by-step:
powershell
Copy
Edit
# Normalize
python scripts/01_normalize_unicode.py --in "raw_data\\**\\*.txt" --out_dir normalized --jobs -1 --verbose

# Language filter
python scripts/03_language_filter.py --in normalized --jobs -1 --strict 0.95 --list_kept kept.lang.txt --list_dropped dropped.lang.txt --verbose

# Safety skim
python scripts/04_safety_skim.py --in normalized --from_list kept.lang.txt --out_dir cleaned --jobs -1 --jsonl_out reports/redactions.jsonl --verbose

# Quality metrics
python scripts/05_quality_metrics.py --in cleaned --jobs 1 --jsonl_out reports/qmetrics.jsonl --list_kept kept.q.txt --list_downweight kept_down.q.txt --list_dropped dropped.q.txt --verbose
📁 Directory Structure
nginx
Copy
Edit
DATA REFINING/
├── raw_data/                # Raw corpus (ignored by git)
├── cleaned_data/            # Cleaned corpus (ignored by git)
├── reports/                 # Metrics, manifests, logs
├── scripts/                 # Core pipeline scripts
│   ├── 01_normalize_unicode.py
│   ├── 03_language_filter.py
│   ├── 04_safety_skim.py
│   ├── 05_quality_metrics.py
│   └── pipeline_run.py
├── models/                  # Optional fastText lid.176.ftz model (ignored by git)
├── .gitignore
├── .gitattributes
└── README.md
📊 Sample Output
Manifest files
kept.lang.txt → Files kept after language filtering

kept.q.txt → High-quality files for training

kept_down.q.txt → Medium-quality files (optional, lower sampling weight)

dropped.q.txt → Rejected files

Reports
reports/redactions.jsonl → Redaction counts per file

reports/qmetrics.jsonl → Full quality metrics (tokens, ratios, etc.)

🔒 Data Privacy & Safety
PII Removal: Emails, phone numbers, credit-card-like numbers, API keys, and high-entropy strings are replaced with <REDACTED:*>.

.gitignore: Protects against accidental upload of gigabytes of raw or cleaned data, logs, or model files.

🧠 Best Practices
Stage	Tip
Normalize	Always enable verbose logging first run to spot encoding issues.
Language Filter	Use --strict 0.90 for exploratory runs; tighten to 0.95 for final curation.
Safety Skim	Review redactions.jsonl for false positives on domain-specific text.
Quality Metrics	Combine kept.q.txt and kept_down.q.txt for training; assign sampling weights.

📦 Version Control
.gitignore ensures raw, cleaned, reports, and models are never committed.

Lightweight repo: only scripts, configs, and documentation.

🤝 Contributing
Fork the repository

Create a feature branch (git checkout -b feature/awesome-improvement)

Commit your changes (git commit -m 'feat: add awesome improvement')

Push to your branch (git push origin feature/awesome-improvement)

Create a Pull Request

🧾 License
MIT License © 2025 Ayush

🙌 Credits
fastText — Language Identification

langid.py — Lightweight language detection

ftfy — Text fixes for mojibake

regex — Advanced pattern matching

💡 Roadmap
 Add automated tests for each stage

 Add Docker support for reproducible Linux environments

 Integrate CI linting and validation via GitHub Actions

 Expand to multi-language pipelines

🛡️ Disclaimer
This pipeline is designed for research and training data preparation.
Always audit sensitive text manually before downstream usage.
can u write it all properly and give me readme.md file
