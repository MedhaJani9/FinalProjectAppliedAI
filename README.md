# Intelligent Document Processing for a Distribution Company's Back Office

Applied AI final project (Option B: Intelligent Document Processing). The project designs, evaluates and recommends an AI system that
**classifies incoming business documents, extracts their fields, and supports cited search / question answering over contracts**,
with humans reviewing anything the system is not confident about.

## 📄 Report

**The technical report is in [`docs/`](docs/):**
- [`docs/IDP_Final_Report.pdf`](docs/IDP_Final_Report.pdf): submission version
- [`docs/IDP_Final_Report.docx`](docs/IDP_Final_Report.docx): editable Word version
- [`docs/architecture.png`](docs/architecture.png): system architecture diagram

## 📓 Notebook (technical demonstration)

[`notebooks/IDP_Final_Project.ipynb`](notebooks/IDP_Final_Project.ipynb) contains executable code, explanatory comments and saved outputs.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MedhaJani9/FinalProjectAppliedAI/blob/main/notebooks/IDP_Final_Project.ipynb)

| Section | Component | Measured with | API key? |
|---|---|---|---|
| A | Document-type classifier: rule vs TF-IDF (word / char) vs MiniLM embeddings, OCR-noise stress test, noise augmentation, confidence routing with an unknown-document guard | Macro-F1, coverage, unknown pass-through, AUROC, latency | No |
| B | Contract clause retrieval: BM25 vs dense vs hybrid (RRF) vs hybrid + cross-encoder rerank on CUAD expert spans | Recall@k, MRR, bootstrap 95% CIs, latency | No |
| C1 | Audit of LLM (Phi-3) field extraction against gold Order IDs | JSON validity, field accuracy | No |
| C2 | *Optional* retrieval-augmented LLM extraction (Groq) | Token-F1, groundedness, tokens | Yes |

### Run it (and how long it takes)
| Option | What you get | Time |
|---|---|---|
| **Just read it** | The notebook is committed with all outputs from a complete run. | 0 min |
| **Full run**: Colab -> `Runtime -> Change runtime type -> T4 GPU` -> `Run all` | Reproduces every number in the report exactly | ~10-15 min (estimate) |
| **Quick run**: set `QUICK_RUN = True` in the first code cell, then `Run all` (any runtime) | Same pipeline on a subset (30 contracts, 3 noise levels); numbers differ slightly | ~11 min measured on a laptop CPU (less now with embedding cache) |

Everything except the optional C2 runs without any API key.

**Optional Groq key (C2 only):** in Colab open the key icon (Secrets) in the left sidebar, add `GROQ_API_KEY`, enable *Notebook access*.
Locally, copy `.env.example` to `.env` (git-ignored) and fill it in. **Never paste a key into a notebook cell.**

**Locally:**
```bash
python -m venv .venv && .venv/Scripts/activate     # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cd notebooks && jupyter nbconvert --to notebook --execute --inplace IDP_Final_Project.ipynb
```
Results (CSV / JSON) and figures are written to `notebooks/results/`.

### Reproducibility
- Datasets are downloaded from **pinned Hugging Face revisions**; all splits and noise are seeded (`SEED = 42`).
- **CompanyDocuments** (AyoubChLin/CompanyDocuments, Apache-2.0): 2,469 invoices, purchase orders and shipping orders (Northwind-based, template-generated).
- **CUAD v1** (theatticusproject/cuad, CC BY 4.0; Hendrycks et al., 2021): 510 commercial contracts with expert clause annotations.

## Repository layout
```
docs/                 report (PDF + DOCX) and architecture diagram
notebooks/            IDP_Final_Project.ipynb (+ results/ with CSV, JSON, figures)
tools/                build_notebook.py (generates the notebook), make_report.py (builds the report from
                      notebooks/results so every number matches), to_word.ps1 (HTML -> DOCX/PDF via Word),
                      make_diagram.py (architecture figure), run_notebook.cmd (local end-to-end run)
requirements.txt      Python dependencies
.env.example          template for the optional local Groq key (real .env is git-ignored)
```
