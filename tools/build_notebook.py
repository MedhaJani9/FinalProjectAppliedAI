"""Builds notebooks/IDP_Final_Project.ipynb from the cell list below."""
import sys
import nbformat as nbf

cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip()))

# --------------------------------------------------------------------------- 0
md(r"""
# Intelligent Document Processing (IDP) for a Distribution Company's Back Office
### Applied AI Final Project: Technical Demonstration (Option B)
**Medha Jani**

In this notebook I build and evaluate the **three core parts** of the IDP system described in my report:

| # | Component | What I measure | Needs API key? |
|---|---|---|---|
| **A** | Document-type **classifier** (with confidence routing and unknown-type detection) | Macro-F1, robustness to OCR noise, share of documents auto-processed, unknown-type detection, latency | No |
| **B** | Clause **retrieval** for contract search / QA (BM25 vs dense vs hybrid vs reranked) | Recall@k, MRR, 95% bootstrap CIs, latency | No |
| **C1** | **Audit** of LLM-extracted fields (the Phi-3 output that comes with the dataset) | JSON validity, field accuracy vs. gold | No |
| **C2** | *(Optional)* LLM **field extraction** from contracts using retrieved evidence | Token-F1, groundedness, tokens, latency | Groq key (Colab Secrets) |

**How to review or re-run this notebook**

| Option | What you get | Time |
|---|---|---|
| **Just read it** | All outputs below are saved from a complete run, so nothing has to be executed. | 0 min |
| **Full run** (`QUICK_RUN = False`) on Colab with a GPU (`Runtime -> Change runtime type -> T4 GPU`, then `Runtime -> Run all`) | Reproduces every number in the report. | about 10-15 min (GPU) |
| **Quick run** (`QUICK_RUN = True` in the first code cell), any runtime including CPU | Same pipeline on a subset (30 contracts, 3 noise levels); numbers differ slightly from the report. | a few minutes |

A full run on a CPU-only runtime also works, but it is slow: most of the time goes into two small neural models (the MiniLM embedder and the cross-encoder reranker).

**Reproducibility.** Both datasets are downloaded at fixed Hugging Face revisions and all randomness is seeded (`SEED = 42`).
Sections A, B and C1 run without any API key. Results and figures are saved to `results/`.

**Datasets**
* **CompanyDocuments** ([AyoubChLin/CompanyDocuments](https://huggingface.co/datasets/AyoubChLin/CompanyDocuments), Apache-2.0): 2,469 text-extracted business documents (invoices, purchase orders, shipping orders) generated from the Northwind trading-company database, plus JSON extractions made by Phi-3-mini.
* **CUAD v1** ([theatticusproject/cuad](https://huggingface.co/datasets/theatticusproject/cuad), CC BY 4.0): 510 real commercial contracts with more than 13,000 clause passages marked by lawyers in 41 categories.

**Optional Groq key (Section C2 only).** In Colab, click the key icon (Secrets) in the left sidebar,
add a secret called `GROQ_API_KEY` and turn on *Notebook access*. Please don't paste a key into a cell. If no key is found, C2 is simply skipped.
""")

# --------------------------------------------------------------------------- setup
md(r"""
## 0. Setup
""")
code(r"""
# ---- Run mode -------------------------------------------------------------------------------------------
# False = full evaluation that reproduces the report (recommended on a GPU runtime, ~10-15 min).
# True  = quick end-to-end check on a subset (fast on CPU); results differ slightly from the report.
QUICK_RUN = False
""")
code(r"""
# Install the few packages Colab does not ship with (no-op if already present).
import sys, subprocess, importlib.util
needed = {"rank_bm25": "rank_bm25", "datasets": "datasets", "sentence_transformers": "sentence-transformers", "groq": "groq"}
missing = [pip for mod, pip in needed.items() if importlib.util.find_spec(mod) is None]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
print("installed:", missing or "nothing (all present)")
""")
code(r"""
import os, re, json, time, random, warnings, platform
from collections import Counter, defaultdict
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import sklearn, torch
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report, roc_auc_score
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from huggingface_hub import hf_hub_download
from datasets import load_dataset

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cpu":
    torch.set_num_threads(min(8, os.cpu_count() or 1))   # more threads than this slows small models down on many laptops
if os.name == "nt":
    # Local Windows runs only: stop Windows 11 "power throttling" (EcoQoS) from parking this long-running process on slow
    # efficiency cores, which made local runs 5-10x slower. No effect on Colab/Linux.
    import ctypes
    class _PPT(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]
    _s = _PPT(1, 1, 0)
    ctypes.windll.kernel32.SetProcessInformation(ctypes.windll.kernel32.GetCurrentProcess(), 4, ctypes.byref(_s), ctypes.sizeof(_s))
RESULTS = "results"; os.makedirs(RESULTS, exist_ok=True)
pd.set_option("display.max_colwidth", 120)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]})

# Pinned dataset revisions -> identical data on every run.
COMPANYDOCS_REV = "25162d0693d709d7ebb43b83be38b6451e2f8ce5"
CUAD_REV = "a3c393f5d103fd0c516374e4fdff676c8176dcb1"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"      # same embedder as our earlier NotebookLM-clone lab
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

print(f"python {platform.python_version()} | numpy {np.__version__} | sklearn {sklearn.__version__} | torch {torch.__version__} | device {DEVICE}")
print("MODE:", "QUICK (subset, numbers differ slightly from the report)" if QUICK_RUN else "FULL (reproduces the report)")
if DEVICE == "cpu" and not QUICK_RUN and "google.colab" in sys.modules:
    print("NOTE: no GPU detected. A full run on CPU is slow; switch to a T4 GPU runtime or set QUICK_RUN = True.")

def save_json(obj, name):
    with open(os.path.join(RESULTS, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=float)
""")

# --------------------------------------------------------------------------- data
md(r"""
## 1. Loading and exploring the data
""")
code(r"""
ops = load_dataset("AyoubChLin/CompanyDocuments", split="train", revision=COMPANYDOCS_REV).to_pandas()
ops = ops.rename(columns={"file_content": "text", "document_type": "label"})[["file_name", "text", "label", "extracted_data"]]
LABELS = sorted(ops.label.unique())
ops["n_words"] = ops.text.str.split().str.len()
print(ops.shape, "| labels:", LABELS, "| duplicate texts:", ops.text.duplicated().sum())
display(ops.groupby("label").n_words.describe().round(1))

cuad_path = hf_hub_download("theatticusproject/cuad", "CUAD_v1/CUAD_v1.json", repo_type="dataset", revision=CUAD_REV)
cuad = json.load(open(cuad_path, encoding="utf-8"))["data"]
contracts = []
for c in cuad:
    p = c["paragraphs"][0]
    ans = {q["id"].split("__")[-1]: q["answers"] for q in p["qas"]}
    contracts.append({"title": c["title"], "context": p["context"], "answers": ans})
clens = np.array([len(c["context"]) for c in contracts])
print(f"CUAD: {len(contracts)} contracts | characters per contract: median {np.median(clens):,.0f}, max {clens.max():,}")
""")
code(r"""
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
ops.label.value_counts().plot.bar(ax=ax[0], color="#4C72B0", rot=0); ax[0].set_title("CompanyDocuments: class counts")
for lab in LABELS:
    ax[1].hist(ops[ops.label == lab].n_words, bins=30, alpha=.6, label=lab)
ax[1].set_title("Words per document"); ax[1].legend(fontsize=8)
prev = pd.Series({k: sum(bool(c["answers"][k]) for c in contracts) / len(contracts) for k in contracts[0]["answers"]}).sort_values()
prev.tail(20).plot.barh(ax=ax[2], color="#55A868", fontsize=7); ax[2].set_title("CUAD: share of contracts containing clause (top 20)")
plt.tight_layout(); plt.savefig(f"{RESULTS}/fig_eda.png", bbox_inches="tight"); plt.show()

print("Example document (first 300 chars):\n", ops.text.iloc[0][:300])
""")
md(r"""
**An observation that changed my evaluation plan.** The CompanyDocuments files are *generated from templates*: the first line of every document
literally names its type ("Invoice", "Purchase Orders", ...). So on clean data, classifying the document type is almost trivial,
and a 100% score would tell us very little about real-world performance. Real incoming mail is scanned (so it has OCR errors), is sometimes cut off,
comes in many layouts, and occasionally includes document types the system was never trained on. For that reason, in Section A I stress-test every
model with **the title line removed + simulated OCR noise** and with **unknown document types**, instead of only reporting the clean score.
""")

# --------------------------------------------------------------------------- A
md(r"""
## 2. Component A: Document-type classification

**Models I compare (from simplest to most complex):**
1. **Rule baseline**: keyword match on the first 200 characters (what a system without ML would do).
2. **TF-IDF (word 1-2 grams) + Logistic Regression**.
3. **TF-IDF (character 3-5 grams) + Logistic Regression**: my expectation is that character n-grams tolerate OCR misspellings better.
4. **MiniLM sentence embeddings + Logistic Regression**: a small pretrained neural encoder (transfer learning).

Split: stratified 70% train / 15% validation (used to choose the threshold) / 15% test, `random_state=42`. In this first experiment the models are trained on **clean** text.
""")
code(r"""
train_df, tmp = train_test_split(ops, test_size=0.30, stratify=ops.label, random_state=SEED)
val_df, test_df = train_test_split(tmp, test_size=0.50, stratify=tmp.label, random_state=SEED)
print({k: len(v) for k, v in {"train": train_df, "val": val_df, "test": test_df}.items()})

# ---- Simulated OCR corruption ------------------------------------------------
CONFUSABLE = {"o": "0", "0": "o", "l": "1", "1": "l", "i": "l", "e": "c", "c": "e", "s": "5", "5": "s",
              "a": "o", "b": "6", "g": "9", "m": "rn", "n": "m", "t": "f", "u": "v", "d": "cl"}
def corrupt(text, p, drop_header, seed):
    # Per-character OCR-style errors with probability p (55% confusable substitution, 25% deletion, 20% spurious space).
    # drop_header removes the first line (the document title), i.e. the cue that makes the clean task trivial.
    rng = np.random.default_rng(seed)
    if drop_header:
        text = text.split("\n", 1)[1] if "\n" in text else text
    out = []
    for ch in text:
        r = rng.random()
        if r >= p:                     out.append(ch)
        else:
            op = rng.random()
            if op < 0.55:              out.append(CONFUSABLE.get(ch.lower(), chr(rng.integers(97, 123))))
            elif op < 0.80:            pass
            else:                      out.append(ch + " ")
    return "".join(out)

ex = test_df.text.iloc[0][:160]
print("CLEAN :", ex.replace("\n", " | "))
print("HARD .1:", corrupt(ex, 0.10, True, 0).replace("\n", " | "))
print("HARD .3:", corrupt(ex, 0.30, True, 0).replace("\n", " | "))
""")
code(r"""
def rule_classify(text):
    head = text[:200].lower()
    if "invoice" in head:          return "Invoices"
    if "purchase order" in head:   return "Purchase Orders"
    if "ship" in head:             return "Shipping Orders"
    return "UNKNOWN"               # counted as an error

embedder = SentenceTransformer(EMBED_MODEL, device=DEVICE)
_emb_cache = {}
def embed(texts, bs=64):
    # Each distinct text is embedded once and cached: several experiments score the same (noisy) texts with
    # different classifiers, so caching halves the runtime without changing any result.
    texts = list(texts)
    todo = list(dict.fromkeys(t for t in texts if t not in _emb_cache))
    if todo:
        for t, e in zip(todo, embedder.encode(todo, batch_size=bs, normalize_embeddings=True, show_progress_bar=False)):
            _emb_cache[t] = e
    return np.stack([_emb_cache[t] for t in texts])

class TfidfLR:
    def __init__(self, **tfidf): self.vec = TfidfVectorizer(sublinear_tf=True, **tfidf); self.clf = LogisticRegression(max_iter=2000, C=10)
    def fit(self, X, y): self.clf.fit(self.vec.fit_transform(X), y); return self
    def predict_proba(self, X): return self.clf.predict_proba(self.vec.transform(X))
    @property
    def classes_(self): return self.clf.classes_

class EmbedLR:
    def __init__(self): self.clf = LogisticRegression(max_iter=2000, C=10)
    def fit(self, X, y): self.clf.fit(embed(X), y); return self
    def predict_proba(self, X): return self.clf.predict_proba(embed(X))
    @property
    def classes_(self): return self.clf.classes_

def make_models():
    return {"TF-IDF word + LR": TfidfLR(ngram_range=(1, 2), min_df=2),
            "TF-IDF char + LR": TfidfLR(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=200_000),
            "MiniLM embed + LR": EmbedLR()}

models, train_time = {}, {}
for name, m in make_models().items():
    t0 = time.perf_counter(); models[name] = m.fit(train_df.text.tolist(), train_df.label.values); train_time[name] = time.perf_counter() - t0
    print(f"trained {name:20s} in {train_time[name]:.2f}s")
""")
code(r"""
def predict(name, texts):
    # Returns (predictions, max-probability confidence, seconds per document)
    t0 = time.perf_counter()
    if name == "Rule baseline":
        preds = np.array([rule_classify(t) for t in texts]); conf = np.ones(len(texts))
    else:
        P = models[name].predict_proba(texts); preds = models[name].classes_[P.argmax(1)]; conf = P.max(1)
    return preds, conf, (time.perf_counter() - t0) / len(texts)

MODEL_NAMES = ["Rule baseline"] + list(models)
NOISE = [0.0, 0.20, 0.30] if QUICK_RUN else [0.0, 0.05, 0.10, 0.20, 0.30]
rows, cache = [], {}
for drop in (False, True):
    for p in NOISE:
        texts = [corrupt(t, p, drop, seed=i) for i, t in enumerate(test_df.text)] if (p > 0 or drop) else test_df.text.tolist()
        cache[(drop, p)] = texts
        for name in MODEL_NAMES:
            preds, conf, spd = predict(name, texts)
            rows.append({"header_removed": drop, "ocr_noise": p, "model": name,
                         "macro_F1": f1_score(test_df.label, preds, average="macro", labels=LABELS),
                         "accuracy": accuracy_score(test_df.label, preds), "ms_per_doc": spd * 1000})
resA = pd.DataFrame(rows)
resA.to_csv(f"{RESULTS}/A_robustness.csv", index=False)
pivot = resA.pivot_table(index=["header_removed", "ocr_noise"], columns="model", values="macro_F1").round(3)[MODEL_NAMES]
display(pivot)
""")
code(r"""
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for k, drop in enumerate((False, True)):
    for name in MODEL_NAMES:
        d = resA[(resA.header_removed == drop) & (resA.model == name)]
        ax[k].plot(d.ocr_noise, d.macro_F1, marker="o", label=name)
    ax[k].set_title(f"Header {'removed' if drop else 'kept'}"); ax[k].set_xlabel("simulated OCR character-error rate")
ax[0].set_ylabel("macro-F1 (test, n=%d)" % len(test_df)); ax[1].legend(fontsize=8)
plt.suptitle("Component A: robustness of document-type classifiers (trained on clean text)")
plt.tight_layout(); plt.savefig(f"{RESULTS}/fig_A_robustness.png", bbox_inches="tight"); plt.show()

lat = resA[(~resA.header_removed) & (resA.ocr_noise == 0)].set_index("model")[["macro_F1", "ms_per_doc"]]
lat["train_s"] = pd.Series(train_time); display(lat.round(4))
""")
md(r"""
### A.2 Does training on noisy data help? (data augmentation)
An obvious fix to try: add OCR-corrupted copies of the training documents with the title removed (noise level drawn uniformly from 0-30%).
""")
code(r"""
aug_texts, aug_labels = train_df.text.tolist(), train_df.label.tolist()
rng = np.random.default_rng(SEED)
for i, (t, y) in enumerate(zip(train_df.text, train_df.label)):
    aug_texts.append(corrupt(t, float(rng.uniform(0, 0.3)), bool(rng.random() < 0.7), seed=10_000 + i)); aug_labels.append(y)

aug_models = {}
for name, m in make_models().items():
    aug_models[name] = m.fit(aug_texts, np.array(aug_labels))
rows = []
for p in NOISE:
    texts = cache[(True, p)]
    for name in aug_models:
        for tag, mdl in (("clean-trained", models[name]), ("noise-augmented", aug_models[name])):
            P = mdl.predict_proba(texts)
            rows.append({"ocr_noise": p, "model": name, "training": tag,
                         "macro_F1": f1_score(test_df.label, mdl.classes_[P.argmax(1)], average="macro")})
resA2 = pd.DataFrame(rows); resA2.to_csv(f"{RESULTS}/A_augmentation.csv", index=False)
display(resA2.pivot_table(index="ocr_noise", columns=["model", "training"], values="macro_F1").round(3))
""")
md(r"""
### A.3 Confidence routing with an unknown-document guard
In a real deployment the classifier should *not* decide everything on its own. A document is auto-processed only if its top-class probability is at least a threshold *t*;
otherwise it goes to a human review queue. Two risks have to be controlled at the same time:

1. **Misclassified known documents** (e.g. an invoice filed as a purchase order).
2. **Unknown document types**: a 3-class model always answers with one of its three classes, even for a contract it has never seen.

I simulate unknown types with the first 1,500 characters of the 510 CUAD contracts, split 50/50 into an *unknown-calibration* half and an
*unknown-test* half. **Threshold rule (chosen on validation data only):** the lowest *t* such that (a) the accuracy of auto-processed validation
documents (hard condition: title removed, 20% OCR noise) is at least 99.5% **and** (b) at most 2% of the unknown-calibration documents get through.
I then report coverage, accuracy and unknown pass-through on the untouched **test** sets for every model.

> My first version of this rule used condition (a) only. Because validation accuracy was already 100%, it picked the lowest threshold (0.34),
> and **every** contract would have been auto-processed as a known type. I kept this finding in the report because it shows that the threshold has to be calibrated against the risk you actually care about.
""")
code(r"""
HARD_P, TARGET_ACC, MAX_UNKNOWN_PASS = 0.20, 0.995, 0.02
ROUTE_MODEL = "TF-IDF char + LR"
ood_all = [c["context"][:1500] for c in contracts]
perm = np.random.default_rng(SEED).permutation(len(ood_all))
ood_cal, ood_test = [ood_all[i] for i in perm[:len(perm) // 2]], [ood_all[i] for i in perm[len(perm) // 2:]]
val_hard = [corrupt(t, HARD_P, True, seed=50_000 + i) for i, t in enumerate(val_df.text)]
test_hard = cache[(True, HARD_P)]
grid = np.round(np.arange(0.34, 1.0, 0.01), 2)

def choose_threshold(mdl):
    Pv = mdl.predict_proba(val_hard); pv, cv = mdl.classes_[Pv.argmax(1)], Pv.max(1)
    cu = mdl.predict_proba(ood_cal).max(1)
    for t in grid:
        auto = cv >= t
        if auto.any() and (pv[auto] == val_df.label.values[auto]).mean() >= TARGET_ACC and (cu >= t).mean() <= MAX_UNKNOWN_PASS:
            return float(t)
    return 0.99

rows, routed = [], {}
for tag, pool in (("clean-trained", models), ("noise-augmented", aug_models)):
    for name, mdl in pool.items():
        t = choose_threshold(mdl)
        Pt = mdl.predict_proba(test_hard); pt_, ct_ = mdl.classes_[Pt.argmax(1)], Pt.max(1)
        c_known_clean = mdl.predict_proba(test_df.text.tolist()).max(1)
        c_unk = mdl.predict_proba(ood_test).max(1)
        auto = ct_ >= t
        rows.append({"model": name, "training": tag, "threshold": t,
                     "coverage_hard": auto.mean(), "auto_accuracy_hard": (pt_[auto] == test_df.label.values[auto]).mean() if auto.any() else np.nan,
                     "accuracy_no_routing_hard": (pt_ == test_df.label.values).mean(),
                     "unknown_auto_processed": (c_unk >= t).mean(),
                     "AUROC_known_vs_unknown": roc_auc_score(np.r_[np.ones(len(c_known_clean)), np.zeros(len(c_unk))], np.r_[c_known_clean, c_unk])})
        routed[(name, tag)] = (pt_, ct_, c_unk, t)
resA4 = pd.DataFrame(rows); resA4.to_csv(f"{RESULTS}/A_routing_ood.csv", index=False)
display(resA4.round(3))

pt, ct, c_unk, THR = routed[(ROUTE_MODEL, "noise-augmented")]
r = resA4[(resA4.model == ROUTE_MODEL) & (resA4.training == "noise-augmented")].iloc[0]
routing = {"model": ROUTE_MODEL + " (noise-augmented)", "threshold": THR, "coverage": r.coverage_hard, "auto_accuracy": r.auto_accuracy_hard,
           "to_human_known": int((ct < THR).sum()), "unknown_auto_processed": r.unknown_auto_processed}
save_json(routing, "A_routing.json"); print(routing)
""")
code(r"""
# Trade-off curves for the chosen model: known-document coverage vs. unknown pass-through as the threshold moves
cov = [(ct >= t).mean() for t in grid]; acc = [(pt[ct >= t] == test_df.label.values[ct >= t]).mean() if (ct >= t).any() else np.nan for t in grid]
unk = [(c_unk >= t).mean() for t in grid]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.plot(grid, cov, label="known docs auto-processed (coverage)"); ax.plot(grid, acc, label="accuracy of auto-processed")
ax.plot(grid, unk, label="unknown docs wrongly auto-processed", c="#C44E52")
ax.axvline(THR, ls="--", c="gray", label=f"threshold chosen on validation = {THR}"); ax.set_xlabel("confidence threshold"); ax.legend(fontsize=7)
ax.set_title(f"Routing trade-off: {ROUTE_MODEL} (augmented), header removed, {int(HARD_P*100)}% noise", fontsize=9)
plt.tight_layout(); plt.savefig(f"{RESULTS}/fig_A_routing.png", bbox_inches="tight"); plt.show()
""")
code(r"""
# Error analysis: confusion matrix + misclassified examples for the routing model at the hard condition
fig, ax = plt.subplots(figsize=(4.8, 4))
ConfusionMatrixDisplay(confusion_matrix(test_df.label, pt, labels=LABELS), display_labels=[l.replace(" ", "\n") for l in LABELS]).plot(ax=ax, colorbar=False)
ax.set_title(f"{ROUTE_MODEL} (augmented)\nheader removed, {int(HARD_P*100)}% noise"); plt.tight_layout()
plt.savefig(f"{RESULTS}/fig_A_confusion.png", bbox_inches="tight"); plt.show()
print(classification_report(test_df.label, pt, digits=3))

worst = test_df.assign(pred=pt, conf=ct, hard_text=cache[(True, HARD_P)])
errs = worst[worst.pred != worst.label]
print(f"{len(errs)} errors at the hard condition. Examples:")
display(errs[["file_name", "label", "pred", "conf", "n_words"]].head(8))
for _, r in errs.head(2).iterrows():
    print("-" * 80, f"\n{r.file_name}: true={r.label} pred={r.pred} conf={r.conf:.2f}\n", r.hard_text[:300])
""")

# --------------------------------------------------------------------------- B
md(r"""
## 3. Component B: Clause retrieval for contract search and question answering

**Task.** An analyst opens a contract and asks a question in plain English (e.g. *"Which state's law governs this agreement?"*).
The system has to retrieve the passage that answers it; an LLM then answers **only from the retrieved passages, with citations**
(the same idea as in my earlier NotebookLM-clone lab). If retrieval misses the passage, the answer cannot be grounded, so retrieval quality sets the ceiling for the whole QA system.

**Ground truth (no manual labelling, no keyword tricks).** The CUAD lawyers marked the exact character spans for each clause type.
I count a chunk as *relevant* if it overlaps a gold span. I use 16 clause types and only the (contract, clause) pairs where the clause actually exists.

**Methods.** BM25 (keyword) / Dense (MiniLM, cosine similarity) / **Hybrid** (BM25 + Dense combined with Reciprocal Rank Fusion, k=60; the method from my NotebookLM clone)
/ **Hybrid + cross-encoder rerank** of the top 20.

**Metrics.** Recall@k = share of questions with at least one relevant chunk in the top k; MRR@10; latency per query. 95% confidence intervals by bootstrapping over questions (2,000 resamples).
""")
code(r"""
QUERIES = {
    "Parties": "Who are the parties to this agreement?",
    "Agreement Date": "What is the date of this agreement?",
    "Effective Date": "When does this agreement become effective?",
    "Expiration Date": "When does the agreement expire and what is the initial term?",
    "Renewal Term": "Does the agreement renew automatically and for how long?",
    "Governing Law": "Which state or country's law governs this agreement?",
    "Termination For Convenience": "Can a party terminate the agreement without cause or for convenience?",
    "Anti-Assignment": "Can a party assign this agreement to another party, or is consent required?",
    "Exclusivity": "Does the agreement grant exclusive rights or require exclusivity?",
    "Non-Compete": "Is there a non-compete restriction on either party?",
    "Cap On Liability": "Is either party's liability capped or limited?",
    "Audit Rights": "Does a party have the right to audit books or records?",
    "Insurance": "What insurance must a party maintain?",
    "Change Of Control": "What happens if a party undergoes a change of control, merger or acquisition?",
    "Minimum Commitment": "Is there a minimum purchase or order commitment?",
    "License Grant": "What license is granted under this agreement?",
}
N_CONTRACTS = 30 if QUICK_RUN else 150   # 150 of 510 contracts (random, seeded) keeps runtime reasonable
CHUNK_WORDS, OVERLAP = 200, 40
rng = np.random.default_rng(SEED)
sample = [contracts[i] for i in sorted(rng.choice(len(contracts), N_CONTRACTS, replace=False))]

def chunk(text):
    # Sliding word windows that remember their character offsets (needed to match gold spans).
    spans = [m.span() for m in re.finditer(r"\S+", text)]
    out, step = [], CHUNK_WORDS - OVERLAP
    for s in range(0, max(len(spans) - OVERLAP, 1), step):
        e = min(s + CHUNK_WORDS, len(spans)); a, b = spans[s][0], spans[e - 1][1]
        out.append({"start": a, "end": b, "text": text[a:b]})
    return out

tok = lambda s: re.findall(r"\w+", s.lower())
t0 = time.perf_counter()
index = []
for c in sample:
    ch = chunk(c["context"])
    index.append({"title": c["title"], "chunks": ch, "bm25": BM25Okapi([tok(x["text"]) for x in ch]),
                  "emb": embed([x["text"] for x in ch], bs=32), "answers": c["answers"]})
index_s = time.perf_counter() - t0
n_chunks = sum(len(d["chunks"]) for d in index)
qa = [(di, cat) for di, d in enumerate(index) for cat in QUERIES if d["answers"].get(cat)]
print(f"{N_CONTRACTS} contracts -> {n_chunks:,} chunks indexed in {index_s:.1f}s | {len(qa)} answerable questions")
""")
code(r"""
reranker = CrossEncoder(RERANK_MODEL, device=DEVICE, max_length=384)   # 200-word chunk + question fits in 384 tokens

def relevant_ids(d, cat):
    gold = [(a["answer_start"], a["answer_start"] + len(a["text"])) for a in d["answers"][cat]]
    return {i for i, ch in enumerate(d["chunks"]) if any(ch["start"] < ge and gs < ch["end"] for gs, ge in gold)}

def rank_all(d, cat, rerank_depth=20):
    # Computes every method's ranking for one question, reusing shared steps.
    # Latency of each method = the time of the steps that method actually needs (e.g. Hybrid = BM25 + Dense + fusion).
    q = QUERIES[cat]
    t0 = time.perf_counter(); bm = np.argsort(-d["bm25"].get_scores(tok(q)), kind="stable"); t_bm = time.perf_counter() - t0
    t0 = time.perf_counter()
    qe = embedder.encode([q], normalize_embeddings=True, show_progress_bar=False)[0]      # query encoding is part of dense latency
    de = np.argsort(-(d["emb"] @ qe), kind="stable"); t_de = time.perf_counter() - t0
    t0 = time.perf_counter()
    fused = defaultdict(float)
    for r in (bm[:50], de[:50]):
        for pos, i in enumerate(r): fused[int(i)] += 1 / (60 + pos + 1)          # Reciprocal Rank Fusion, k = 60
    hyb = sorted(fused, key=fused.get, reverse=True); t_fu = time.perf_counter() - t0
    t0 = time.perf_counter()
    top = hyb[:rerank_depth]
    s = reranker.predict([(q, d["chunks"][i]["text"]) for i in top], batch_size=32, show_progress_bar=False)
    rr = [top[i] for i in np.argsort(-s)] + hyb[rerank_depth:]; t_rr = time.perf_counter() - t0
    ms = lambda *t: 1000 * sum(t)
    return {"BM25": (list(bm), ms(t_bm)), "Dense": (list(de), ms(t_de)), "Hybrid": (hyb, ms(t_bm, t_de, t_fu)),
            "Hybrid+Rerank": (rr, ms(t_bm, t_de, t_fu, t_rr))}

def rank(d, cat, method):
    return rank_all(d, cat)[method][0]

METHODS = ["BM25", "Dense", "Hybrid", "Hybrid+Rerank"]
recs, t_start = [], time.perf_counter()
for n, (di, cat) in enumerate(qa):
    rel = relevant_ids(index[di], cat)
    for m, (r, ms) in rank_all(index[di], cat).items():
        first = next((p for p, i in enumerate(r[:10]) if i in rel), None)
        recs.append({"doc": di, "category": cat, "method": m, "ms": ms, "first_rel_rank": first,
                     "top1": r[0], "n_chunks": len(index[di]["chunks"]), "n_rel": len(rel)})
    if (n + 1) % 250 == 0: print(f"  {n + 1}/{len(qa)} questions evaluated ({time.perf_counter() - t_start:.0f}s)")
resB = pd.DataFrame(recs)
for k in (1, 3, 5, 10): resB[f"R@{k}"] = resB.first_rel_rank.apply(lambda x: x is not None and not pd.isna(x) and x < k).astype(float)
resB["RR"] = resB.first_rel_rank.apply(lambda x: 0.0 if x is None or pd.isna(x) else 1 / (x + 1))
resB.to_csv(f"{RESULTS}/B_per_query.csv", index=False)
print("median chunks per contract:", int(resB.n_chunks.median()), "| median relevant chunks per question:", int(resB.n_rel.median()))
""")
code(r"""
def boot_ci(x, n=2000, seed=SEED):
    r = np.random.default_rng(seed); x = np.asarray(x)
    m = r.choice(x, (n, len(x)), replace=True).mean(1); return np.percentile(m, [2.5, 97.5])

summary = []
for m in METHODS:
    d = resB[resB.method == m]
    row = {"method": m, "n_questions": len(d)}
    for k in (1, 3, 5, 10): row[f"Recall@{k}"] = d[f"R@{k}"].mean()
    lo, hi = boot_ci(d["R@5"]); row["Recall@5 95% CI"] = f"[{lo:.3f}, {hi:.3f}]"
    row["MRR@10"] = d.RR.mean(); lo, hi = boot_ci(d.RR); row["MRR 95% CI"] = f"[{lo:.3f}, {hi:.3f}]"
    row["median ms/query"] = d.ms.median()
    summary.append(row)
resB_sum = pd.DataFrame(summary); resB_sum.to_csv(f"{RESULTS}/B_summary.csv", index=False)
display(resB_sum.round(3))

# Paired bootstrap: is the difference between methods real or noise?
piv = resB.pivot_table(index=["doc", "category"], columns="method", values="RR")
pairs = [("Hybrid", "BM25"), ("Hybrid", "Dense"), ("Hybrid+Rerank", "Hybrid")]
paired = []
for a, b in pairs:
    diff = (piv[a] - piv[b]).values; lo, hi = boot_ci(diff)
    paired.append({"comparison": f"{a} - {b}", "MRR diff": diff.mean(), "95% CI": f"[{lo:.3f}, {hi:.3f}]", "significant": not (lo <= 0 <= hi)})
display(pd.DataFrame(paired).round(3)); save_json({"summary": summary, "paired": paired, "index_seconds": index_s, "n_chunks": n_chunks}, "B_results.json")
""")
code(r"""
cat_tbl = resB.pivot_table(index="category", columns="method", values="R@5")[METHODS]
cat_tbl["n"] = resB[resB.method == "BM25"].groupby("category").size()
cat_tbl = cat_tbl.sort_values("Hybrid+Rerank"); cat_tbl.to_csv(f"{RESULTS}/B_by_category.csv"); display(cat_tbl.round(2))

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.3]})
x = np.arange(4); w = 0.2
for j, m in enumerate(METHODS):
    d = resB_sum.set_index("method").loc[m]
    ax[0].bar(x + (j - 1.5) * w, [d["Recall@1"], d["Recall@3"], d["Recall@5"], d["MRR@10"]], w, label=m)
ax[0].set_xticks(x, ["Recall@1", "Recall@3", "Recall@5", "MRR@10"]); ax[0].set_ylim(0, 1); ax[0].legend(fontsize=8); ax[0].set_title(f"Retrieval quality (n={len(qa)} questions)")
im = ax[1].imshow(cat_tbl[METHODS].values, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
ax[1].set_yticks(range(len(cat_tbl)), [f"{c} (n={n})" for c, n in zip(cat_tbl.index, cat_tbl.n)], fontsize=7)
ax[1].set_xticks(range(4), METHODS, fontsize=8); ax[1].set_title("Recall@5 by clause type")
for i in range(len(cat_tbl)):
    for j in range(4): ax[1].text(j, i, f"{cat_tbl[METHODS].values[i, j]:.2f}", ha="center", va="center", fontsize=6)
plt.tight_layout(); plt.savefig(f"{RESULTS}/fig_B_retrieval.png", bbox_inches="tight"); plt.show()
""")
code(r"""
# Error analysis: questions where even the best method misses the gold passage in the top 5
best = resB[(resB.method == "Hybrid+Rerank") & (resB["R@5"] == 0)]
print(f"{len(best)} of {len(qa)} questions missed at Recall@5 by Hybrid+Rerank. Misses by category:")
print(best.category.value_counts().to_string())
for _, r in best.sample(min(3, len(best)), random_state=SEED).iterrows():
    d = index[r.doc]; gold = d["answers"][r.category][0]["text"]
    print("=" * 90, f"\n[{r.category}] {d['title'][:70]}\nGOLD : {gold[:250]}\nTOP-1: {d['chunks'][r.top1]['text'][:250]}")
""")

# --------------------------------------------------------------------------- C1
md(r"""
## 4. Component C1: Auditing LLM field extraction (no API key needed)

CompanyDocuments comes with JSON fields extracted from every document by **Phi-3-mini** (a small LLM). Before a company trusts output like this,
it should measure it. The **file name** of each document contains its true Order ID (e.g. `invoice_10873.pdf`), which gives me a gold label for one field.
I compare (a) the Phi-3 output with (b) a 3-line regex extractor, and also check how often the LLM output is valid JSON at all.
This is the evidence behind the design choice in my architecture: *template rules first, LLM second, validation always*.
""")
code(r"""
def parse_llm_json(s):
    s = re.sub(r"^```(json)?|```$", "", (s or "").strip(), flags=re.M).strip()
    try: return json.loads(s)
    except Exception: return None

def find_key(obj, pattern):
    # Depth-first search for the first value whose key matches the pattern (Phi-3 output uses varying nesting).
    if isinstance(obj, dict):
        for k, v in obj.items():
            if re.fullmatch(pattern, re.sub(r"[\s_]", "", k), flags=re.I) and not isinstance(v, (dict, list)): return str(v)
        for v in obj.values():
            r = find_key(v, pattern)
            if r is not None: return r
    if isinstance(obj, list):
        for v in obj:
            r = find_key(v, pattern)
            if r is not None: return r
    return None

def regex_order_id(text):
    m = re.search(r"Order ID:?\s*(\d{4,6})", text) or re.search(r"Order ID\s*\n(?:.*\n){0,4}?\s*(\d{5})\s*\n", text)
    return m.group(1) if m else None

audit = ops.copy()
audit["gold_id"] = audit.file_name.str.extract(r"(\d{4,6})")[0]
audit["json"] = audit.extracted_data.apply(parse_llm_json)
audit["llm_valid_json"] = audit.json.notna()
audit["llm_id"] = audit.json.apply(lambda j: find_key(j, r"orderid") if j is not None else None)
audit["rx_id"] = audit.text.apply(regex_order_id)
audit["llm_correct"] = audit.llm_id.astype(str).str.strip() == audit.gold_id
audit["rx_correct"] = audit.rx_id == audit.gold_id
tblC1 = audit.groupby("label").agg(n=("gold_id", "size"), llm_valid_json=("llm_valid_json", "mean"),
                                   llm_order_id_acc=("llm_correct", "mean"), regex_order_id_acc=("rx_correct", "mean"))
tblC1.loc["ALL"] = [len(audit), audit.llm_valid_json.mean(), audit.llm_correct.mean(), audit.rx_correct.mean()]
tblC1.to_csv(f"{RESULTS}/C1_extraction_audit.csv"); display(tblC1.round(4))
bad = audit[~audit.llm_correct]
print(f"LLM Order-ID failures: {len(bad)} -> invalid JSON: {(~bad.llm_valid_json).sum()}, field missing: {(bad.llm_valid_json & bad.llm_id.isna()).sum()}, wrong value: {(bad.llm_valid_json & bad.llm_id.notna()).sum()}")
display(bad[bad.llm_valid_json][["file_name", "gold_id", "llm_id"]].head(6))
""")
md(r"""
### C1.2 Harder fields on invoices: order date, total, and every line item
For invoices, the template makes the true values recoverable from the text itself (I parse the gold values with simple rules): `Order Date`, `TotalPrice`
and the **line-item table** (product ID, quantity, unit price; 4 lines per product). I count an extraction as *line-item correct* only if the LLM returns
exactly the same list of (ID, quantity, unit price) tuples. Then I test the validation rule from my architecture:
*the sum of quantity x unit price over the extracted line items must equal the extracted total*. The gold tables always satisfy this rule
(checked below), so every rule violation is a real extraction error.
""")
code(r"""
def find_items(obj):
    # Longest list of dicts in the JSON = the extracted line items.
    best = []
    if isinstance(obj, dict):
        for v in obj.values():
            r = find_items(v); best = r if len(r) > len(best) else best
    if isinstance(obj, list):
        if obj and all(isinstance(x, dict) for x in obj) and len(obj) > len(best): best = obj
        for v in obj:
            r = find_items(v); best = r if len(r) > len(best) else best
    return best

num = lambda s: float(re.sub(r"[^0-9.]", "", str(s)) or "nan")
def gold_item_tuples(t):
    m = re.search(r"Unit Price\n(.*?)\n\s*\n", t, flags=re.S)
    if not m: return None
    L = [l.strip() for l in m.group(1).split("\n") if l.strip()]
    if len(L) % 4: return None
    return [(int(L[i]), num(L[i + 2]), num(L[i + 3])) for i in range(0, len(L), 4)]      # (product id, quantity, unit price)
def llm_item_tuples(items):
    try: return [(int(num(find_key(x, r"productid"))), num(find_key(x, r"quantity")), num(find_key(x, r"unitprice"))) for x in items]
    except Exception: return None

inv = audit[audit.label == "Invoices"].copy()
inv["gold_date"] = inv.text.str.extract(r"Order Date:\s*(\d{4}-\d{2}-\d{2})")[0]
inv["gold_total"] = inv.text.str.extract(r"TotalPrice\s*\n?\s*([\d.]+)")[0].astype(float)
inv["gold_items"] = inv.text.apply(gold_item_tuples)
inv["llm_date"] = inv.json.apply(lambda j: find_key(j, r"orderdate") if j else None)
inv["llm_total"] = inv.json.apply(lambda j: num(find_key(j, r"total(price)?")) if j else np.nan)
inv["llm_items"] = inv.json.apply(lambda j: llm_item_tuples(find_items(j)) if j else None)
has_gold = inv.gold_items.notna()
gold_consistent = inv[has_gold].apply(lambda r: np.isclose(sum(q * p for _, q, p in r.gold_items), r.gold_total, atol=0.01), axis=1)
print(f"gold tables parsed: {has_gold.sum()}/{len(inv)}; gold tables satisfying sum = total: {gold_consistent.mean():.3f}")

def err_type(r):
    g, l = r.gold_items, r.llm_items
    if l is None:                    return "unparsable items"
    if l == g:                       return "correct"
    if len(l) < len(g):              return "line item dropped"
    if len(l) > len(g):              return "extra line item"
    return "values misaligned (ID / quantity / price)"
inv.loc[has_gold, "item_result"] = inv[has_gold].apply(err_type, axis=1)
inv["llm_items_sum"] = inv.llm_items.apply(lambda l: sum(q * p for _, q, p in l) if l else np.nan)
inv["sum_check_fails"] = ~np.isclose(inv.llm_items_sum, inv.llm_total, atol=0.01)

# Validation 2: product master-data lookup. In the company this table comes from the ERP; here we rebuild the 77-product
# catalog (product ID -> name) from the invoice texts, which stands in for ERP master data (it never uses the LLM output).
def gold_names(t):
    m = re.search(r"Unit Price\n(.*?)\n\s*\n", t, flags=re.S)
    L = [l.strip() for l in m.group(1).split("\n") if l.strip()] if m else []
    return [(int(L[i]), L[i + 1]) for i in range(0, len(L) - 3, 4)] if L and len(L) % 4 == 0 else []
catalog = {pid: name for t in inv.text for pid, name in gold_names(t)}
def catalog_fails(j):
    try:
        return any(catalog.get(int(num(find_key(x, r"productid")))) != str(find_key(x, r"productname")).strip() for x in find_items(j))
    except Exception:
        return True
inv["catalog_check_fails"] = inv.json.apply(lambda j: catalog_fails(j) if j else True)
print(f"product catalog: {len(catalog)} products")
g = inv[has_gold]; wrong = g.item_result != "correct"
c12 = {"invoices": len(inv), "gold_items_parsable": int(has_gold.sum()),
       "order_date_acc": float((inv.llm_date == inv.gold_date).mean()),
       "total_acc": float(np.isclose(inv.llm_total, inv.gold_total, atol=0.01).mean()),
       "line_items_exact_acc": float((~wrong).mean()), "invoices_with_line_item_errors": int(wrong.sum()),
       "error_types": g[wrong].item_result.value_counts().to_dict(),
       "sum_check_detected": int((wrong & g.sum_check_fails).sum()),
       "sum_check_recall": float((wrong & g.sum_check_fails).sum() / max(wrong.sum(), 1)),
       "sum_check_false_alarms": int((~wrong & g.sum_check_fails).sum()),
       "catalog_check_detected": int((wrong & g.catalog_check_fails).sum()),
       "catalog_check_false_alarms": int((~wrong & g.catalog_check_fails).sum()),
       "both_checks_detected": int((wrong & (g.sum_check_fails | g.catalog_check_fails)).sum()),
       "both_checks_recall": float((wrong & (g.sum_check_fails | g.catalog_check_fails)).sum() / max(wrong.sum(), 1)),
       "both_checks_false_alarms": int((~wrong & (g.sum_check_fails | g.catalog_check_fails)).sum()),
       "undetected_errors": int((wrong & ~(g.sum_check_fails | g.catalog_check_fails)).sum())}
save_json(c12, "C1_invoice_fields.json"); print(json.dumps(c12, indent=1))
ex = g[wrong].head(3)
for _, r in ex.iterrows():
    print("-" * 80, f"\n{r.file_name}: {r.item_result}\n  gold (id, qty, price): {r.gold_items}\n  LLM  (id, qty, price): {r.llm_items}\n  LLM total {r.llm_total} vs sum of LLM items {r.llm_items_sum:.2f}")
""")

# --------------------------------------------------------------------------- C2
md(r"""
## 5. Component C2 (optional): Retrieval-augmented LLM extraction from contracts

For three contract fields (**Governing Law, Agreement Date, Parties**) I retrieve the top-5 chunks with Hybrid+Rerank (Component B)
and ask an LLM (Groq, `openai/gpt-oss-20b`) to return JSON `{"value": ..., "evidence": "<verbatim quote>"}`, or `null` if the passages do not contain the answer.

* **Field accuracy**: SQuAD-style token-F1 between `value` and the best-matching CUAD gold answer.
* **Groundedness**: the `evidence` quote must appear (ignoring whitespace differences) in the retrieved passages, so a person can check the claim.
* **Operational**: tokens per field (from the API `usage` field) and latency.

This section runs only if `GROQ_API_KEY` is available (Colab Secrets or a local, git-ignored `.env` file); otherwise it is skipped.
""")
code(r"""
def get_groq_key():
    try:
        from google.colab import userdata          # Colab Secrets (preferred)
        return userdata.get("GROQ_API_KEY")
    except Exception:
        pass
    try:
        from dotenv import load_dotenv; load_dotenv()
    except Exception:
        pass
    return os.environ.get("GROQ_API_KEY")

GROQ_KEY = get_groq_key()
RUN_C2 = bool(GROQ_KEY)
print("Groq key found -> running C2" if RUN_C2 else "No GROQ_API_KEY found -> skipping C2 (Sections A, B, C1 are unaffected).")
""")
code(r"""
C2_FIELDS = ["Governing Law", "Agreement Date", "Parties"]
C2_N, LLM_MODEL = 30, "openai/gpt-oss-20b"

def norm_tokens(s):
    s = re.sub(r"[^a-z0-9 ]", " ", str(s).lower()); return [t for t in s.split() if t not in {"a", "an", "the", "and", "of"}]
def token_f1(pred, gold):
    p, g = norm_tokens(pred), norm_tokens(gold)
    common = sum((Counter(p) & Counter(g)).values())
    if not p or not g or common == 0: return float(p == g)
    pr, rc = common / len(p), common / len(g); return 2 * pr * rc / (pr + rc)
squash = lambda s: re.sub(r"\s+", " ", str(s)).strip().lower()

PROMPT = ('You extract one field from a contract. Use ONLY the numbered passages. Field: "{field}" ({question}).\n'
          'Return strict JSON: {{"value": <short answer or null>, "evidence": <verbatim quote from the passages or null>}}.\n'
          'If the passages do not state it, return {{"value": null, "evidence": null}}.\n\n{ctx}')

if RUN_C2:
    from groq import Groq
    client = Groq(api_key=GROQ_KEY)
    c2_docs = sorted(np.random.default_rng(SEED + 1).choice(len(index), C2_N, replace=False))
    out = []
    for di in c2_docs:
        d = index[di]
        for field in C2_FIELDS:
            top = rank(d, field, "Hybrid+Rerank")[:5]
            ctx = "\n\n".join(f"[{n+1}] {d['chunks'][i]['text']}" for n, i in enumerate(top))
            golds = [a["text"] for a in d["answers"].get(field, [])]
            t0 = time.perf_counter()
            r = None
            for attempt in range(8):
                try:
                    r = client.chat.completions.create(model=LLM_MODEL, temperature=0, response_format={"type": "json_object"},
                                                       messages=[{"role": "user", "content": PROMPT.format(field=field, question=QUERIES[field], ctx=ctx)}])
                    break
                except Exception as e:
                    print(f"  retry {attempt + 1} ({type(e).__name__})")
                    time.sleep(min(60, 8 * (attempt + 1)))  # back off for free-tier rate limits
            ms = (time.perf_counter() - t0) * 1000
            if r is None:                                  # give up on this one call, but keep the run going
                out.append({"doc": d["title"][:60], "field": field, "gold": golds[0] if golds else None, "pred": None, "f1": 0.0,
                            "abstained": True, "gold_exists": bool(golds), "grounded": False, "tokens": 0, "ms": ms})
                continue
            js = parse_llm_json(r.choices[0].message.content) or {}
            val, ev = js.get("value"), js.get("evidence")
            if isinstance(val, (list, dict)): val = "; ".join(map(str, val.values() if isinstance(val, dict) else val))
            out.append({"doc": d["title"][:60], "field": field, "gold": golds[0] if golds else None, "pred": val,
                        "f1": (max(token_f1(val, g) for g in golds) if golds and val else float(not golds and not val)),
                        "abstained": val is None, "gold_exists": bool(golds),
                        "grounded": bool(ev) and squash(ev) in squash(ctx), "tokens": r.usage.total_tokens, "ms": ms})
    resC2 = pd.DataFrame(out); resC2.to_csv(f"{RESULTS}/C2_llm_extraction.csv", index=False)
    tblC2 = resC2.groupby("field").agg(n=("f1", "size"), token_F1=("f1", "mean"), grounded=("grounded", "mean"),
                                       abstain_rate=("abstained", "mean"), tokens=("tokens", "mean"), ms=("ms", "median"))
    tblC2.loc["ALL"] = [len(resC2), resC2.f1.mean(), resC2.grounded.mean(), resC2.abstained.mean(), resC2.tokens.mean(), resC2.ms.median()]
    display(tblC2.round(3)); display(resC2.sort_values("f1").head(8)[["field", "gold", "pred", "f1", "grounded"]])
    save_json(tblC2.reset_index().to_dict("records"), "C2_summary.json")
""")

code(r"""
# C2 error analysis: is token-F1 the right metric here?
# CUAD's gold "answer" for Governing Law is the whole clause sentence, so a correct short answer ("State of Kansas")
# gets a low token-F1. Dates are written in many formats ("Dec. 8, 2005" vs "December 8, 2005").
# So I also score each field in a way that matches what a user actually needs:
#   Governing Law : correct if every word of the answer appears in the lawyer-marked clause
#   Agreement Date: correct if both parse to the same calendar date; if the contract only has a blank template date
#                   (e.g. "[*], 2019" or "this ___ day of ___"), abstaining counts as correct
# Parties has several gold spans per contract, so it keeps token-F1.
import os, re, datetime as dt
import pandas as pd
from dateutil import parser as dparser

if os.path.exists("results/C2_llm_extraction.csv"):
    c2r = pd.read_csv("results/C2_llm_extraction.csv")
    _tok = lambda s: [t for t in re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split() if t not in {"a", "an", "the", "and", "of"}]

    def to_date(s):
        # parse a date string; None if it is missing, a blank template, or has no day/month
        if not isinstance(s, str) or not re.search(r"\d", s): return None
        s = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", s).replace("day of", "")
        try:
            a = dparser.parse(s, fuzzy=True, default=dt.datetime(1900, 1, 1))
            b = dparser.parse(s, fuzzy=True, default=dt.datetime(1901, 2, 2))
        except (ValueError, OverflowError):
            return None
        return a.date() if a == b else None          # different results -> some part (day/month/year) was missing

    def field_correct(r):
        pred = r.pred if isinstance(r.pred, str) and r.pred.strip() else None
        if r.field == "Governing Law":
            if not r.gold_exists: return pred is None
            return pred is not None and len(_tok(pred)) > 0 and set(_tok(pred)) <= set(_tok(r.gold))
        if r.field == "Agreement Date":
            g = to_date(r.gold) if r.gold_exists else None
            if g is None: return pred is None or to_date(pred) is None
            return to_date(pred) == g
        return None

    c2r["field_correct"] = c2r.apply(field_correct, axis=1)
    sub = c2r[c2r.field != "Parties"].copy(); sub["field_correct"] = sub.field_correct.astype(float)
    tblC2b = sub.groupby("field").agg(n=("f1", "size"), token_F1=("f1", "mean"),
                                                                field_accuracy=("field_correct", "mean"))
    print(tblC2b.round(3).to_string())
    print("\nRemaining Agreement Date errors (real mistakes, not formatting):")
    bad = c2r[(c2r.field == "Agreement Date") & (c2r.field_correct == False)]
    print(bad[["gold", "pred"]].to_string())
    pd.Series({f: float(v) for f, v in tblC2b.field_accuracy.items()}).to_json("results/C2_field_accuracy.json")
else:
    print("C2 was skipped (no API key), so there is nothing to analyse here.")
""")

# --------------------------------------------------------------------------- summary
md(r"""
## 6. Evaluation summary (measured results only)
Every number below is computed in this notebook. Anything that is not in this table is a *proposed* evaluation (see the report).
""")
code(r"""
def a(model, drop, p, train="clean"):
    if train == "clean": return resA[(resA.model == model) & (resA.header_removed == drop) & (resA.ocr_noise == p)].macro_F1.iloc[0]
    return resA2[(resA2.model == model) & (resA2.training == "noise-augmented") & (resA2.ocr_noise == p)].macro_F1.iloc[0]
bs = resB_sum.set_index("method")
ood = resA4[(resA4.model == ROUTE_MODEL) & (resA4.training == "noise-augmented")].iloc[0]
rows = [
    ("Technical", "A  Macro-F1, clean test (best ML / rule)", f"{max(a(m, False, 0) for m in models):.3f} / {a('Rule baseline', False, 0):.3f}"),
    ("Technical", "A  Macro-F1, header removed + 20% OCR noise: rule / word / char / embed (clean-trained)",
        " / ".join(f"{a(m, True, .2):.3f}" for m in MODEL_NAMES)),
    ("Technical", "A  Macro-F1, header removed + 30% noise, char model: clean-trained -> augmented",
        f"{a(ROUTE_MODEL, True, .3):.3f} -> {a(ROUTE_MODEL, True, .3, 'aug'):.3f}"),
    ("Technical", "B  Recall@5 (BM25 / Dense / Hybrid / Hybrid+Rerank)", " / ".join(f"{bs.loc[m, 'Recall@5']:.3f}" for m in METHODS)),
    ("Technical", "B  MRR@10 (BM25 / Dense / Hybrid / Hybrid+Rerank)", " / ".join(f"{bs.loc[m, 'MRR@10']:.3f}" for m in METHODS)),
    ("Technical", "C1 Phi-3 Order-ID accuracy vs regex (gold = file name)", f"{tblC1.loc['ALL', 'llm_order_id_acc']:.4f} vs {tblC1.loc['ALL', 'regex_order_id_acc']:.4f}"),
    ("Operational", f"A  Auto-processed share at threshold {THR} (hard condition)", f"{routing['coverage']:.3f} (accuracy {routing['auto_accuracy']:.4f})"),
    ("Risk", "A  Unknown-type docs (contracts) wrongly auto-processed", f"{ood['unknown_auto_processed']:.3f} of {len(ood_test)} held-out contracts (AUROC {ood['AUROC_known_vs_unknown']:.3f})"),
    ("Operational", "A  Latency ms/doc (char model, CPU/GPU of this run)", f"{lat.loc[ROUTE_MODEL, 'ms_per_doc']:.3f}"),
    ("Operational", "B  Median latency ms/query (Hybrid / Hybrid+Rerank)", f"{bs.loc['Hybrid', 'median ms/query']:.1f} / {bs.loc['Hybrid+Rerank', 'median ms/query']:.1f}"),
    ("Risk", "C1 LLM output that is not valid JSON", f"{1 - tblC1.loc['ALL', 'llm_valid_json']:.4f}"),
    ("Technical", "C1 Phi-3 invoice fields: date / total / all line items exactly correct",
        f"{c12['order_date_acc']:.4f} / {c12['total_acc']:.4f} / {c12['line_items_exact_acc']:.4f}"),
    ("Risk", "C1 Invoices with line-item errors detected by validation rules",
        f"sum check {c12['sum_check_detected']}, + catalog check {c12['both_checks_detected']} of {c12['invoices_with_line_item_errors']} (false alarms: {c12['both_checks_false_alarms']})"),
]
if RUN_C2:
    rows += [("Technical", "C2 Field token-F1 (RAG + LLM, 30 contracts x 3 fields)", f"{tblC2.loc['ALL', 'token_F1']:.3f}"),
             ("Risk", "C2 Evidence quote grounded in retrieved text", f"{tblC2.loc['ALL', 'grounded']:.3f}"),
             ("Operational", "C2 Mean tokens / field (cost driver)", f"{tblC2.loc['ALL', 'tokens']:.0f}")]
final = pd.DataFrame(rows, columns=["type", "criterion", "measured value"])
final.to_csv(f"{RESULTS}/summary_measured.csv", index=False)
display(final)
print("Environment:", DEVICE, "| run finished", time.strftime("%Y-%m-%d %H:%M"))
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
                  "colab": {"provenance": []}}
nbf.write(nb, sys.argv[1])
print("wrote", sys.argv[1], len(cells), "cells")
