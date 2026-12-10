# Trust-regulated, audit-calibrated escalation (TRACE) for generative AI in knowledge work

Research code, data and manuscript for a submission to the *Data and Information Management*
special issue "Generative AI for Knowledge Work: Trust, Productivity, and Information Quality"
(https://www.sciencedirect.com/special-issue/337946/generative-ai-for-knowledge-work-trust-productivity-and-information-quality).

## Status

Submitted to Data and Information Management (special issue VSI: GenAI_KW) on 10 December 2026. See `SUBMISSION.md`.

## Contents

| Path | Description |
|---|---|
| `manuscript/main.tex`, `manuscript/main.pdf` | Manuscript (elsarticle) and compiled PDF |
| `manuscript/manuscript_anonymized.tex`, `manuscript/title_page.tex` | Double-anonymised manuscript and separate title page |
| `manuscript/submission/` | Files ready for upload (anonymised PDF and source, title page, figures, highlights, cover letter, anonymised supplementary code and data) |
| `manuscript/highlights.txt`, `manuscript/cover_letter.txt` | Submission materials |
| `code/score_llm.py` | Scores Qwen2.5-0.5B/1.5B/3B/7B/14B-Instruct on nine MMLU knowledge-work subjects (7B/14B in 4-bit on a GPU) |
| `code/trace_sim.py` | TRACE (renewal-optimal probing; `Trace2`), TRACE-G (multi-resolution group prices), baselines, reviewer simulator, episode runner |
| `code/run_experiments.py` | Main, sensitivity, affective-reviewer, model-capability, horizon, mixed-stream and trajectory experiments |
| `code/analyze.py` | Tables, figures and statistics |
| `data/llm_qwen*.csv` | Item-level outputs of the five models (prediction, correctness, uncertainty) |
| `results/` | Raw experiment results and summaries |

## Reproduce

```bash
pip install numpy scipy scikit-learn pandas matplotlib torch transformers datasets
python code/score_llm.py Qwen/Qwen2.5-0.5B-Instruct data/llm_qwen05b.csv
python code/score_llm.py Qwen/Qwen2.5-1.5B-Instruct data/llm_qwen15b.csv
# on a GPU (e.g. a Colab T4):
python code/score_llm.py Qwen/Qwen2.5-3B-Instruct data/llm_qwen3b.csv
python code/score_llm.py Qwen/Qwen2.5-7B-Instruct data/llm_qwen7b.csv 4bit
python code/score_llm.py Qwen/Qwen2.5-14B-Instruct data/llm_qwen14b.csv 4bit
export OMP_NUM_THREADS=1
python code/run_experiments.py main
python code/run_experiments.py sens Qwen2.5-0.5B 0.20
python code/run_experiments.py sens Qwen2.5-1.5B 0.15
python code/run_experiments.py horizon Qwen2.5-1.5B 0.12
python code/run_experiments.py mixed
python code/run_experiments.py affect Qwen2.5-0.5B 0.20
python code/run_experiments.py affect Qwen2.5-1.5B 0.15
python code/run_experiments.py capability
python code/run_experiments.py traces
python code/analyze.py
cd manuscript && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

All experiments run on a 4-core CPU in under 30 minutes after scoring.
