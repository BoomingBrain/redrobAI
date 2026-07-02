# India Runs Data & AI Challenge - Submission

This repository contains the full source code for our candidate ranking system.

## Setup Instructions

1. **Clone the repository.**
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Place the data:** Ensure the `candidates.jsonl` file is accessible.

## Reproduction Command

To reproduce the `submission.csv` exactly as submitted, run this single command:

```bash
python run_pipeline.py --candidates ./candidates.jsonl --out ./submission.csv
```

The script runs end-to-end (no pre-computation steps required) and will complete in roughly ~90 seconds on a standard CPU.

## Architecture & Methodology
We implemented a two-stage CPU-bound deterministic ranker:
1. **Stage 1**: Extracts core text fields and applies strict honeypot filters (Title Trap, Ghost Candidate Trap, Wrapper Trap) before using a highly optimized TF-IDF sparse dot product against the JD for semantic scoring.
2. **Stage 2**: Processes the top 1,000 for rigorous feature analysis (title chasing, open source contributions, specific skills boosts, and JD constraints). Final scoring is multiplicative and deterministic.

No GPUs are used, and no network calls are made during the ranking step.
