# Intelligent Document Processing for a Distribution Company's Back Office

**Applied AI Final Project, Option B (Intelligent Document Processing)** by Medha Jani

For this project I designed, evaluated and wrote a recommendation for an AI system that **classifies incoming business documents
(invoices, purchase orders, shipping orders), extracts and validates their fields, and lets analysts search contracts and get answers
with citations**. Anything the system is not confident about goes to a person for review.

## Report

**The technical report is in the [`docs/`](docs/) folder:**
- [`docs/IDP_Final_Report.pdf`](docs/IDP_Final_Report.pdf): submission version
- [`docs/IDP_Final_Report.docx`](docs/IDP_Final_Report.docx): Word version
- [`docs/architecture.png`](docs/architecture.png): system architecture diagram

## Notebook (technical demonstration)

[`notebooks/IDP_Final_Project.ipynb`](notebooks/IDP_Final_Project.ipynb) contains the code, explanations and saved outputs.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MedhaJani9/FinalProjectAppliedAI/blob/main/notebooks/IDP_Final_Project.ipynb)

| Section | Component | How I measured it | API key? |
|---|---|---|---|
| A | Document-type classifier: keyword rule vs TF-IDF (word / character) vs MiniLM embeddings, OCR-noise stress test, noise augmentation, confidence routing with an unknown-document guard | Macro-F1, coverage, unknown pass-through, AUROC, latency | No |
| B | Contract clause retrieval: BM25 vs dense vs hybrid (RRF) vs hybrid + cross-encoder rerank, scored against CUAD lawyer annotations | Recall@k, MRR, bootstrap 95% CIs, latency | No |
| C1 | Audit of the Phi-3 LLM's invoice field extraction, plus two validation rules | JSON validity, field accuracy, errors caught | No |
| C2 | Retrieval-augmented LLM extraction of contract fields (Groq, `openai/gpt-oss-20b`) | Token-F1, groundedness, tokens | Yes (optional) |

### Running it
| Option | What you get | Time |
|---|---|---|
| **Just read it** | The notebook is saved with all outputs from a complete run. | 0 min |
| **Full run**: in Colab, `Runtime -> Change runtime type -> T4 GPU`, then `Run all` | Reproduces the numbers in the report | ~10-15 min (estimate) |
| **Quick run**: set `QUICK_RUN = True` in the first code cell, then `Run all` (any runtime) | Same pipeline on a subset (30 contracts, 3 noise levels); numbers differ slightly | ~10 min on a laptop CPU |

Everything except C2 runs without an API key; without a key, C2 is skipped automatically.

**Groq key for C2 (optional).** In Colab, click the key icon (Secrets) in the left sidebar, add `GROQ_API_KEY` and turn on *Notebook access*.
For a local run, copy `.env.example` to `.env` and put your key there (`.env` is in `.gitignore`, so it is never uploaded). Never paste a key into a notebook cell.

**Running locally:**
```bash
python -m venv .venv && .venv/Scripts/activate     # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cd notebooks && jupyter nbconvert --to notebook --execute --inplace IDP_Final_Project.ipynb
```
Result tables (CSV / JSON) and figures are saved to `notebooks/results/`.

### Data and reproducibility
- Both datasets are downloaded at **fixed Hugging Face revisions**, and all splits and noise are seeded (`SEED = 42`).
- **CompanyDocuments** (AyoubChLin/CompanyDocuments, Apache-2.0): 2,469 invoices, purchase orders and shipping orders generated from the Northwind database.
- **CUAD v1** (theatticusproject/cuad, CC BY 4.0): 510 commercial contracts with clause annotations by lawyers.

## Repository layout
```
docs/                 report (PDF + DOCX) and architecture diagram
notebooks/            IDP_Final_Project.ipynb and results/ (CSV, JSON, figures)
tools/                helper scripts: notebook builder, report and diagram scripts, local run script
requirements.txt      Python dependencies
.env.example          template for the optional local Groq key (the real .env is git-ignored)
```
