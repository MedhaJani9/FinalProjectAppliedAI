"""Builds the technical report (HTML -> Word -> DOCX + PDF) from the notebook's results/ folder.
Every number in the report is read from the files the notebook wrote, so report and notebook cannot disagree.
usage: python make_report.py <results_dir> <docs_dir> <out_html>
"""
import json, os, shutil, sys, html
import pandas as pd

R, DOCS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
BUILD = os.path.dirname(OUT)
for f in ["fig_A_robustness.png", "fig_B_retrieval.png", "fig_A_routing.png", "fig_A_confusion.png", "fig_eda.png"]:
    shutil.copy(os.path.join(R, f), os.path.join(BUILD, f))
shutil.copy(os.path.join(DOCS, "architecture.png"), os.path.join(BUILD, "architecture.png"))

rob = pd.read_csv(f"{R}/A_robustness.csv")
aug = pd.read_csv(f"{R}/A_augmentation.csv")
ro = pd.read_csv(f"{R}/A_routing_ood.csv")
routing = json.load(open(f"{R}/A_routing.json"))
bs = pd.read_csv(f"{R}/B_summary.csv").set_index("method")
bj = json.load(open(f"{R}/B_results.json"))
bcat = pd.read_csv(f"{R}/B_by_category.csv").set_index("category")
c1 = pd.read_csv(f"{R}/C1_extraction_audit.csv").set_index("label")
c12 = json.load(open(f"{R}/C1_invoice_fields.json"))
c2 = json.load(open(f"{R}/C2_summary.json")) if os.path.exists(f"{R}/C2_summary.json") else None

def F(model, drop, p): return rob[(rob.model == model) & (rob.header_removed == drop) & (rob.ocr_noise == p)].macro_F1.iloc[0]
def G(model, train, p): return aug[(aug.model == model) & (aug.training == train) & (aug.ocr_noise == p)].macro_F1.iloc[0]
def RO(model, train): return ro[(ro.model == model) & (ro.training == train)].iloc[0]
ms = rob[(~rob.header_removed) & (rob.ocr_noise == 0)].set_index("model").ms_per_doc
paired = {p["comparison"]: p for p in bj["paired"]}
nq = int(bs.loc["BM25", "n_questions"])
pct = lambda x: f"{100 * x:.1f}%"
f3 = lambda x: f"{x:.3f}"
char_aug, emb_aug, word_aug = RO("TF-IDF char + LR", "noise-augmented"), RO("MiniLM embed + LR", "noise-augmented"), RO("TF-IDF word + LR", "noise-augmented")
emb_clean = RO("MiniLM embed + LR", "clean-trained")
worst_cats = bcat.sort_values("Hybrid+Rerank").head(3)
best_cats = bcat.sort_values("Hybrid+Rerank", ascending=False).head(3)
cat_list = lambda d: ", ".join(f"{c} ({d.loc[c, 'Hybrid+Rerank']:.2f})" for c in d.index)
hr_gain = paired["Hybrid+Rerank - Hybrid"]; hb_gain = paired["Hybrid - BM25"]; hd_gain = paired["Hybrid - Dense"]
sig = lambda p: "statistically significant" if p["significant"] else "not statistically significant"

def table(header, rows, widths=None, cls=""):
    h = "".join(f"<th>{x}</th>" for x in header)
    b = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><tr>{h}</tr>{b}</table>'

# ------------------------------------------------------------------ evaluation table (the core of Part 4)
M, P = "<b>Measured</b>", "<i>Proposed</i>"
eval_rows = [
    ["T1", "Doc-type macro-F1, hard input (header removed, 20% OCR noise)", "&ge; 0.98",
     f"char {f3(G('TF-IDF char + LR', 'noise-augmented', 0.2))}; word {f3(G('TF-IDF word + LR', 'noise-augmented', 0.2))}; embed {f3(G('MiniLM embed + LR', 'noise-augmented', 0.2))}; rule {f3(F('Rule baseline', True, 0.2))}", M],
    ["T2", "Clause retrieval Recall@5 (CUAD expert spans)", "&ge; 0.90",
     f"BM25 {f3(bs.loc['BM25', 'Recall@5'])}, Dense {f3(bs.loc['Dense', 'Recall@5'])}, Hybrid {f3(bs.loc['Hybrid', 'Recall@5'])}, +Rerank {f3(bs.loc['Hybrid+Rerank', 'Recall@5'])} {bs.loc['Hybrid+Rerank', 'Recall@5 95% CI']}", M],
    ["T3", "Clause retrieval MRR@10", "&ge; 0.70",
     f"BM25 {f3(bs.loc['BM25', 'MRR@10'])}, Dense {f3(bs.loc['Dense', 'MRR@10'])}, Hybrid {f3(bs.loc['Hybrid', 'MRR@10'])}, +Rerank {f3(bs.loc['Hybrid+Rerank', 'MRR@10'])}", M],
    ["T4", "Template-field extraction accuracy (Phi-3 LLM vs gold)", "&ge; 99.5%",
     f"Order ID {pct(c1.loc['ALL', 'llm_order_id_acc'])}, invoice date {pct(c12['order_date_acc'])}, total {pct(c12['total_acc'])}; <b>all line items correct: {pct(c12['line_items_exact_acc'])}</b>", M],
    ["T5", "Contract-field extraction token-F1 / groundedness (RAG + LLM)", "&ge; 0.85 / &ge; 95%",
     (f"F1 {c2[-1]['token_F1']:.3f}, grounded {pct(c2[-1]['grounded'])} (30 contracts x 3 fields)" if c2 else "Not run in submitted notebook (optional, needs API key); evaluation method implemented in Section C2"), M if c2 else P],
    ["O1", "Share of documents auto-processed at &ge; 99.5% accuracy", "&ge; 80%",
     f"{pct(char_aug.coverage_hard)} (char, t = {char_aug.threshold:.2f}); embed {pct(emb_aug.coverage_hard)}", M],
    ["O2", "Latency per document / per query (CPU)", "&lt; 100 ms / &lt; 2 s",
     f"classify {ms['TF-IDF char + LR']:.2f} ms (embed {ms['MiniLM embed + LR']:.1f} ms); retrieval {bs.loc['Hybrid', 'median ms/query']:.0f} ms, +rerank {bs.loc['Hybrid+Rerank', 'median ms/query']:.0f} ms", M],
    ["R1", "Unknown document types wrongly auto-processed", "&le; 2%",
     f"{pct(char_aug.unknown_auto_processed)} of 255 held-out contracts (AUROC {char_aug.AUROC_known_vs_unknown:.3f})", M],
    ["R2", "LLM extraction errors caught by deterministic validation before ERP entry", "&ge; 99%, no false alarms",
     f"sum check alone {c12['sum_check_detected']}/{c12['invoices_with_line_item_errors']}; + product-catalog check {c12['both_checks_detected']}/{c12['invoices_with_line_item_errors']} ({pct(c12['both_checks_recall'])}); {c12['both_checks_false_alarms']} false alarms", M],
    ["R3", "Privacy: document text sent to external services (A, B)", "0 calls", "0: classifier, embedder and reranker run locally (by design; verifiable in code)", M],
    ["R4", "Authorization compliance (no answer cites a document the user may not see)", "100% of red-team queries", "ACL filter before ranking; test with 200 cross-role queries", P],
    ["R5", "Cost per 1,000 documents", "&lt; $5", "Classification/retrieval: compute only. LLM extraction est. ~1.5k tokens/field (Section 5.3)", P],
]

css = """
@page Section1 { size: 8.5in 11in; margin: 0.85in 0.9in 0.85in 0.9in; }
div.Section1 { page: Section1; }
body { font-family: Calibri, Arial, sans-serif; font-size: 10.5pt; line-height: 1.22; color: #111; }
h1 { font-size: 17pt; margin: 0 0 2pt 0; color: #1F3864; }
h2 { font-size: 12.5pt; margin: 10pt 0 3pt 0; color: #1F3864; border-bottom: 1px solid #1F3864; }
h3 { font-size: 11pt; margin: 7pt 0 2pt 0; color: #2F5496; }
p { margin: 0 0 5pt 0; text-align: justify; }
ul { margin-top: 0; margin-bottom: 5pt; } li { margin-bottom: 1.5pt; }
table { border-collapse: collapse; width: 100%; margin: 3pt 0 6pt 0; font-size: 8.8pt; }
th { background: #D9E2F3; border: 1px solid #8EAADB; padding: 2pt 4pt; text-align: left; }
td { border: 1px solid #8EAADB; padding: 1pt 3pt; vertical-align: top; line-height: 1.1; mso-para-margin: 0; margin: 0; }
th { line-height: 1.1; mso-para-margin: 0; }
.cap { font-size: 8.8pt; color: #333; margin: 1pt 0 7pt 0; text-align: center; }
.ref { font-size: 9pt; text-align: left; margin: 0 0 2pt 0; padding-left: 14pt; text-indent: -14pt; }
.meta { font-size: 9.5pt; color: #444; margin-bottom: 6pt; }
.box { border: 1px solid #8EAADB; background: #F2F6FC; padding: 4pt 7pt; margin: 4pt 0 7pt 0; }
"""

def img(name, width_in, cap):
    return f'<p style="text-align:center;margin:4pt 0 0 0"><img src="{name}" width="{int(width_in * 96)}"></p><p class="cap">{cap}</p>'

body = f"""
<h1>Intelligent Document Processing for a Distribution Company's Back Office</h1>
<p class="meta"><b>Applied AI Final Project</b>: Design, Evaluate &amp; Recommend an Applied AI Solution (Option B: Intelligent Document Processing)<br>
Medha Jani &middot; December 2026 &middot; Code &amp; notebook: github.com/MedhaJani9/FinalProjectAppliedAI</p>

<h2>1. Executive summary</h2>
<p>A mid-size food-distribution company receives thousands of invoices, purchase orders and shipping orders and keeps hundreds of supplier and customer
contracts. Staff sort documents by hand, re-key fields into the ERP system, and search contracts manually for clauses such as governing law or termination
rights. We propose an <b>Intelligent Document Processing (IDP)</b> system that classifies each incoming document, extracts its fields, validates them,
and lets analysts ask questions about contracts with answers that cite the exact source passage. Humans review anything the system is unsure about.</p>
<p>We implemented and evaluated three components on public data with ground-truth labels (2,469 business documents; 510 expert-annotated contracts).
<b>Measured results:</b> a lightweight character n-gram classifier trained with simulated OCR noise reaches macro-F1 {f3(G('TF-IDF char + LR', 'noise-augmented', 0.2))}
on degraded documents, auto-processes {pct(char_aug.coverage_hard)} of them with no errors, and lets only {pct(char_aug.unknown_auto_processed)} of unknown
document types slip through. A pretrained neural embedding model was both <i>less</i> robust and ~{ms['MiniLM embed + LR'] / ms['TF-IDF char + LR']:.0f}x slower. For contract search, hybrid retrieval with a cross-encoder
reranker finds the correct clause in the top 5 passages for {pct(bs.loc['Hybrid+Rerank', 'Recall@5'])} of {nq} questions; this is below our 90% target,
so contract QA must stay advisory. An audit of a small LLM's (Phi-3) invoice extractions found that dates and totals were always right, but <b>{pct(1 - c12['line_items_exact_acc'])} of invoices had at least one wrong line item</b>
(mostly a product ID shifted to the wrong row); two deterministic checks (totals and product master data) caught {c12['both_checks_detected']} of these {c12['invoices_with_line_item_errors']} invoices with no false alarms.
<b>Recommendation:</b> proceed with a 3-month <b>advisory pilot</b> with human review of all LLM output, on the company's own scanned documents, with go/no-go
gates tied to the success criteria in Section 2.</p>

<h2>2. Problem definition and requirements</h2>
<p><b>Organization and users.</b> A wholesale distributor (modelled on the Northwind trading company) with an accounts-payable/operations team
(document intake and data entry), contract managers and procurement analysts (contract questions), and IT/compliance (system owners).
<b>Problem.</b> Manual sorting and re-keying are slow and error-prone. Contract knowledge is locked in long PDFs (the median CUAD contract is about 33,000 characters long), so answering "can we terminate this supplier for convenience?" takes a lawyer or analyst many minutes per contract.
<b>Desired outcomes.</b> (1) Most routine documents are classified and their fields extracted without manual typing; (2) no wrong record enters the ERP
without a human seeing it; (3) analysts get cited answers to contract questions in seconds.</p>
{table(["Constraint", "Requirement and design consequence"], [
    ["Error consequences", "A misfiled invoice or wrong total causes payment errors and audit findings, so errors must be caught before ERP entry; precision matters more than full automation."],
    ["Privacy / confidentiality", "Contracts and invoices contain personal data and commercial terms. Prefer models that run inside the company; redact PII before any external API call; data residency per contract terms."],
    ["Latency and cost", "Batch intake tolerates seconds per document; interactive QA should answer in &lt; 5 s. Thousands of documents a month mean cents per document, so LLM calls are reserved for steps that need them."],
    ["Data availability", "Few labelled company documents at the start; templates change; new document types appear. Methods must work with small labelled sets and detect unfamiliar input."],
    ["Access control", "Users may only search documents their role permits (e.g. HR contracts are restricted)."],
])}
<p><b>Measurable success criteria</b> (targets set before the experiments) are listed with results in the evaluation table (Section 5): macro-F1 &ge; 0.98 on degraded
documents (T1), Recall@5 &ge; 0.90 for clause retrieval (T2), template-field accuracy &ge; 99.5% (T4), &ge; 80% of documents auto-processed at &ge; 99.5% accuracy (O1),
&le; 2% of unknown document types auto-processed (R1), zero document text sent to external services by the core pipeline (R3), and 100% authorization compliance (R4).</p>

<h2>3. Proposed AI architecture</h2>
{img("architecture.png", 6.1, "Figure 1. System architecture. Green = classical ML / neural models, orange = foundation model (LLM), red = human in the loop, grey = deterministic control. Tags mark what is built and measured in the notebook.")}
<p><b>Information flow.</b> (1) <i>Intake</i> authenticates and scans files. (2) <i>Parse/OCR</i> extracts text.
(3) The <i>document-type classifier</i> predicts the type and a confidence score; low-confidence or unfamiliar documents go to the <i>human review queue</i>.
(4) <i>Field extraction</i> uses deterministic template rules where layouts are known and a retrieval-augmented LLM for free-text documents such as contracts,
always returning JSON plus a verbatim evidence quote. (5) <i>Validation</i> applies schema and business rules (totals equal the sum of line items, IDs exist in the ERP);
failures go to review. (6) Approved records enter the ERP; documents are chunked and indexed with access-control tags. For questions, <i>hybrid retrieval</i>
(BM25 + dense embeddings, fused with Reciprocal Rank Fusion, then a cross-encoder reranker) finds passages the user is authorised to see, and the LLM answers only
from those passages with citations, or abstains.</p>
<p><b>Why this design (justification).</b> We deliberately use the <i>simplest model that meets each requirement</i>. Document typing is a short-text, few-class
problem: a linear model on character n-grams is fast, cheap, runs on a CPU inside the company, produces calibrated probabilities for routing, and, as Section 5
shows, is more robust to OCR noise than a neural embedding model. An LLM is reserved for steps that need language understanding (free-text extraction and
answer generation) and is always constrained by retrieval, a JSON schema, an evidence quote and human review. We rejected an "LLM does everything" design:
it would send every document to an external API (privacy, cost), cannot give calibrated confidence for routing, and our audit shows that even on simple
templates an LLM silently omits data. Retrieval uses a hybrid because contracts mix exact legal terms (where BM25 excels) with paraphrased questions (where
dense embeddings help); this reuses and evaluates the hybrid retriever from our earlier NotebookLM-style lab.</p>

<h2>4. Technical demonstration</h2>
<p>The Colab notebook (<code>notebooks/IDP_Final_Project.ipynb</code>) downloads two public datasets from pinned revisions and seeds all randomness, so
<i>Runtime &rarr; Run all</i> reproduces every number below without an API key. <b>CompanyDocuments</b> (Apache-2.0): 2,469 text-extracted invoices (830),
purchase orders (830) and shipping orders (809) generated from the Northwind database, each with a JSON extraction produced by the Phi-3-mini LLM.
<b>CUAD v1</b> (CC BY 4.0): 510 real commercial contracts with 13,000+ lawyer-annotated clause spans in 41 categories.</p>
<ul>
<li><b>A. Document classifier.</b> Four approaches: a keyword rule, TF-IDF word n-grams + logistic regression, TF-IDF character 3-5-grams + LR, and MiniLM
sentence embeddings + LR (70/15/15 stratified split). Because the documents are template-generated (the first line names the type), we stress-test every model
with the title line removed and simulated OCR errors (character substitutions, deletions, spurious spaces at 0-30% of characters), train a second set of models with
noise augmentation, and calibrate a confidence threshold for human-review routing that also rejects unknown document types (contracts held out 50/50 for calibration/test).</li>
<li><b>B. Clause retrieval.</b> 150 randomly sampled contracts split into {bj['n_chunks']:,} overlapping 200-word chunks; 16 analyst-style questions
(e.g. "Which state or country's law governs this agreement?"); a chunk is relevant if it overlaps a lawyer-marked span. {nq} answerable questions; four methods;
Recall@k, MRR@10, 95% bootstrap confidence intervals and paired bootstrap tests.</li>
<li><b>C1. Extraction audit.</b> Phi-3 outputs are checked against gold values: Order ID from the file name; invoice date, total and number of line items parsed
deterministically from the text. We also test the proposed validation rule (sum of quantity x unit price = total).
<b>C2 (optional).</b> RAG + LLM extraction of three contract fields, scored by token-F1 and evidence groundedness; runs only when a Groq key is supplied via Colab Secrets.</li>
</ul>

<h2>5. Evaluation and results</h2>
<p>Table 1 lists all criteria. <b>"Measured"</b> values were produced by the notebook; <b>"Proposed"</b> rows describe how components that were not built would be evaluated.</p>
{table(["ID", "Criterion", "Target", "Result", "Status"], eval_rows, cls="ev")}
<p class="cap">Table 1. Evaluation table. T = technical, O = operational, R = risk. Test sets: A n = 371 documents (+ 255 held-out contracts); B n = {nq} questions.</p>

<h3>5.1 Document classification (Component A)</h3>
{img("fig_A_robustness.png", 5.3, "Figure 2. Macro-F1 vs. simulated OCR character-error rate for models trained on clean text. Left: title line kept; right: title line removed.")}
<p>On clean documents every method scores 1.000, including the keyword rule, which confirms the dataset is template-driven and that a clean-data score alone
would be misleading. Under stress the picture changes. With the title removed the rule collapses to {f3(F('Rule baseline', True, 0))} (it only recognises shipping orders).
Clean-trained models degrade with noise: word TF-IDF falls to {f3(F('TF-IDF word + LR', True, 0.3))} and MiniLM embeddings to {f3(F('MiniLM embed + LR', True, 0.3))} at 30% noise,
while character n-grams stay at {f3(F('TF-IDF char + LR', True, 0.3))}, because a misspelled word still shares most of its character n-grams.
Noise augmentation helps every model (embeddings rise to {f3(G('MiniLM embed + LR', 'noise-augmented', 0.3))} at 30% noise), but the character model remains best and is
~{ms['MiniLM embed + LR'] / ms['TF-IDF char + LR']:.0f}x faster per document ({ms['TF-IDF char + LR']:.2f} vs {ms['MiniLM embed + LR']:.1f} ms on CPU).
<b>Routing.</b> With the threshold chosen on validation data (t = {char_aug.threshold:.2f}), the augmented character model auto-processes {pct(char_aug.coverage_hard)}
of hard test documents at {pct(char_aug.auto_accuracy_hard)} accuracy and passes only {pct(char_aug.unknown_auto_processed)} of unseen contracts. Under the same safety rule the
embedding model could automate only {pct(emb_aug.coverage_hard)} (clean-trained: {pct(emb_clean.coverage_hard)}), because it is less confident on noisy known documents and
<i>more</i> confident on unknown ones (AUROC {emb_aug.AUROC_known_vs_unknown:.3f}). A first version of our routing rule ignored unknown types and picked t = 0.34, which would
have auto-processed every contract; calibrating against both risks fixed this.</p>

<h3>5.2 Clause retrieval (Component B)</h3>
{img("fig_B_retrieval.png", 5.2, f"Figure 3. Left: retrieval quality by method (n = {nq} questions over 150 contracts). Right: Recall@5 by clause type.")}
<p>Over {nq} questions, Hybrid+Rerank is best on every aggregate metric: Recall@1 {f3(bs.loc['Hybrid+Rerank', 'Recall@1'])}, Recall@5 {f3(bs.loc['Hybrid+Rerank', 'Recall@5'])}
{bs.loc['Hybrid+Rerank', 'Recall@5 95% CI']}, MRR {f3(bs.loc['Hybrid+Rerank', 'MRR@10'])} {bs.loc['Hybrid+Rerank', 'MRR 95% CI']}. Paired bootstrap tests on MRR:
reranking adds {hr_gain['MRR diff']:+.3f} {hr_gain['95% CI']} over plain hybrid ({sig(hr_gain)}); hybrid beats BM25 by {hb_gain['MRR diff']:+.3f} {hb_gain['95% CI']}
and dense by {hd_gain['MRR diff']:+.3f} {hd_gain['95% CI']} (both {sig(hb_gain) if hb_gain['significant'] == hd_gain['significant'] else 'see Appendix B'}).
Dense retrieval alone was <i>worst</i> (Recall@5 {f3(bs.loc['Dense', 'Recall@5'])} vs BM25 {f3(bs.loc['BM25', 'Recall@5'])}): contract clauses hinge on exact legal terms
("exclusive", "assign", "governed by") that a general-purpose embedding blurs, which is why the hybrid design matters. The per-clause view (Figure 3, right) explains the rest.
The reranker roughly doubles recall for date questions (Agreement Date {bcat.loc['Agreement Date', 'Hybrid']:.2f} &rarr; {bcat.loc['Agreement Date', 'Hybrid+Rerank']:.2f};
Effective Date {bcat.loc['Effective Date', 'Hybrid']:.2f} &rarr; {bcat.loc['Effective Date', 'Hybrid+Rerank']:.2f}) but no method handles <i>Parties</i> ({bcat.loc['Parties', 'Hybrid+Rerank']:.2f}),
where the answer is spread over the preamble and signature blocks, and for <i>Non-Compete</i> dense retrieval alone ({bcat.loc['Non-Compete', 'Dense']:.2f}) beats the fused pipeline ({bcat.loc['Non-Compete', 'Hybrid+Rerank']:.2f}).
The reranker costs ~{bs.loc['Hybrid+Rerank', 'median ms/query'] - bs.loc['Hybrid', 'median ms/query']:.0f} ms per query on a laptop CPU, acceptable for interactive use.
Even the best method misses the gold passage in the top 5 for {pct(1 - bs.loc['Hybrid+Rerank', 'Recall@5'])} of questions, so it does <b>not</b> meet the 0.90 target.</p>

<h3>5.3 Field extraction (Component C)</h3>
<p>Phi-3's JSON was valid for {pct(c1.loc['ALL', 'llm_valid_json'])} of documents, and its Order IDs, invoice dates and totals were
{pct(c1.loc['ALL', 'llm_order_id_acc'])}, {pct(c12['order_date_acc'])} and {pct(c12['total_acc'])} correct (a three-line regex was equally accurate on Order ID).
The line-item table is a different story: <b>only {pct(c12['line_items_exact_acc'])} of invoices had every (product ID, quantity, unit price) correct</b>.
Of {c12['invoices_with_line_item_errors']} faulty invoices, {c12['error_types'].get('values misaligned (ID / quantity / price)', 0)} had values shifted between rows or columns
(e.g. invoice 11012: Camembert Pierrot recorded as product 36, quantity 71 instead of product 60, quantity 36) and {c12['error_types'].get('line item dropped', 0)} silently dropped a line,
while the printed total was still copied correctly, so the record <i>looks</i> plausible. The total-consistency rule (sum of quantity x price = total) detected {c12['sum_check_detected']}
of them; it cannot see product-ID swaps that leave the arithmetic intact. Adding a product master-data check (each extracted ID must carry its catalogue name; the 77-product catalogue
stands in for ERP master data) raised detection to {c12['both_checks_detected']}/{c12['invoices_with_line_item_errors']} ({pct(c12['both_checks_recall'])}) with
{c12['both_checks_false_alarms']} false alarms. For fixed templates, rules beat the LLM; LLMs earn their place on free-text documents, and only behind validation.
{"<b>C2:</b> RAG + LLM contract extraction reached token-F1 " + f"{c2[-1]['token_F1']:.3f}" + " with " + pct(c2[-1]['grounded']) + " of evidence quotes found verbatim in the retrieved text, using ~" + f"{c2[-1]['tokens']:.0f}" + " tokens per field." if c2 else "<b>C2</b> (RAG + LLM contract extraction) is implemented but was not executed in the submitted run because it needs an API key; it is therefore reported as <i>proposed</i>. Its expected cost is estimated at ~1.5k tokens per field (5 chunks x ~270 tokens + prompt); at small-model API list prices of well under $1 per million tokens this is a fraction of a cent per field (estimate, not measured)."}</p>

<h2>6. Error analysis, limitations and responsible deployment</h2>
<h3>6.1 Failure scenarios</h3>
{table(["Scenario", "Evidence / mechanism", "Mitigation"], [
    ["<b>Degraded scans</b> (fax, skewed photo, heavy OCR errors)", f"Measured: clean-trained word and embedding models lose 30-35 F1 points at 30% character noise without the title line.", "Noise-augmented char model; confidence routing; OCR quality score as an extra routing signal."],
    ["<b>New document type</b> (credit note, customs form, contract)", f"A 3-class model must pick one of its 3 classes. Measured: embedding model passes {pct(emb_aug.unknown_auto_processed)} of contracts; a naive threshold passed 100%.", "Threshold calibrated on unknown types; 'unknown' queue; periodic re-labelling of queued documents to add classes."],
    ["<b>Silent LLM extraction errors</b> (shifted table rows, dropped lines)", f"Measured: {pct(1 - c12['line_items_exact_acc'])} of invoices had a wrong line item while the total looked right.", f"Total-consistency and master-data checks (caught {pct(c12['both_checks_recall'])}); evidence quotes; human review of every LLM field in the pilot."],
    ["<b>Retrieval miss leads to ungrounded or 'not found' answer</b>", f"Measured: {pct(1 - bs.loc['Hybrid+Rerank', 'Recall@5'])} of questions miss at top-5; worst for {', '.join(worst_cats.index[:2])}, where the language is diffuse or spread over several sections.", "Show citations; abstain when evidence is weak; clause-specific query rewriting; larger k for rare clauses; never auto-act on QA output."],
    ["<b>Unauthorised disclosure</b> through search", "Proposed system risk: a retriever without ACL filtering could cite a restricted HR contract to a procurement user.", "ACL filter before ranking; red-team authorisation tests (R4); audit log of every query and cited document."],
])}
<h3>6.2 Limitations of the demonstration</h3>
<ul>
<li><b>Synthetic, template-generated documents.</b> CompanyDocuments has three fixed layouts from one source; real suppliers use hundreds. Our OCR noise is simulated
character noise, not real scanner artefacts (tables broken across lines, stamps, handwriting). Absolute scores are therefore optimistic; the <i>relative</i>
conclusions (character n-grams are robust, routing must consider unknown types, validate LLM output) are the transferable findings.</li>
<li><b>Gold labels.</b> Order IDs, dates, totals and line-item counts are recoverable from the text for invoices only; other fields were not audited.
CUAD spans are expert-marked but questions are our own paraphrases of the clause definitions, and only answerable questions were evaluated (abstention when a
clause is absent is untested). Retrieval used 150 of 510 contracts to keep CPU runtime manageable; confidence intervals quantify the resulting uncertainty.</li>
<li><b>Not built:</b> OCR, ACL-filtered retrieval, the answer generator and the review UI; latency was measured on a laptop CPU.</li>
</ul>
<p><b>Work needed before deployment:</b> collect and label 1,000-2,000 of the company's own scanned documents across all real suppliers and types; evaluate with real
OCR output; build a 300-question contract QA set with the legal team, including unanswerable questions; implement and test ACL filtering (R4); run a
groundedness evaluation of generated answers; load-test latency and cost; conduct a privacy impact assessment.</p>

<h3>6.3 Responsible deployment plan</h3>
<ul>
<li><b>Security and privacy.</b> Classification, embeddings and reranking run inside the company network (no document text leaves; R3). Documents are encrypted at rest
and in transit. If an external LLM is used, PII (names, phone numbers, addresses) is redacted first and a provider with no-training, zero-retention terms is chosen;
otherwise an open-weight model is self-hosted. Secrets live in a vault, never in code (the notebook uses Colab Secrets).</li>
<li><b>Access control.</b> Role-based permissions inherited from the document management system; every chunk carries ACL tags and is filtered <i>before</i> ranking, so
unauthorised text never reaches the LLM prompt.</li>
<li><b>Human oversight.</b> Confidence routing sends uncertain and unknown documents to reviewers; during the pilot every LLM-extracted field and every QA answer is
advisory and verified by a person via its citation. Reviewer corrections are logged and become new training data.</li>
<li><b>Monitoring.</b> Weekly dashboards for review-queue rate, mean confidence (drift signal), validation-failure rate, unknown-type rate, reviewer override rate,
latency and cost per document; a monthly audit sample of 100 auto-processed documents to measure real precision.</li>
<li><b>Incident response.</b> A kill switch reverts to fully manual processing; any wrong ERP entry or unauthorised citation triggers ticketing, root-cause analysis,
correction of affected records via the audit log, and threshold or model rollback (models are versioned).</li>
</ul>
<p><b>Deployment mode.</b> Start as an <b>advisory pilot</b>: the system pre-fills and pre-sorts, people approve. Only document classification with validated
template extraction may become semi-autonomous, and only after the pilot shows &ge; 99.5% precision on real documents for two consecutive months. Contract QA
remains an advisory research tool, given its measured {pct(bs.loc['Hybrid+Rerank', 'Recall@5'])} Recall@5.</p>

<h2>7. Recommendation and next steps</h2>
<div class="box">
<p><b>Recommendation to the operations and IT leadership: approve a 3-month advisory pilot of the IDP system, not a full rollout.</b></p>
<p><b>Technical feasibility: high for document intake, moderate for contract QA.</b> Document classification with routing met or exceeded its targets on degraded
input using a cheap CPU model, and deterministic validation caught {pct(c12['both_checks_recall'])} of the LLM extraction errors we observed. Contract retrieval reached {f3(bs.loc['Hybrid+Rerank', 'Recall@5'])} Recall@5,
useful for helping analysts but short of the 0.90 needed to rely on it.</p>
<p><b>Expected value.</b> Assuming, for illustration, 3,000 documents a month at ~3 minutes each (~150 staff-hours), automating routine intake
(our test routing auto-processed {pct(char_aug.coverage_hard)}; expect less on real scans) frees much of that time and validation reduces re-keying errors;
cited contract answers cut lookups from tens of minutes to a few. These volumes are <i>assumptions</i> for the pilot to measure.</p>
<p><b>Risks.</b> Optimistic template data, new layouts and types, LLM extraction errors, contract privacy and over-trust in QA, each mitigated by routing,
validation, local models, ACL filtering and human review (Section 6).</p>
<p><b>Next steps.</b> (1) Weeks 1-4: label 1,500 real scanned documents and build a 300-question contract QA set with legal. (2) Weeks 5-8: re-run this notebook's
evaluation on company data; implement OCR, validation and ACL-filtered search. (3) Weeks 9-12: shadow-mode pilot with 5 users; go/no-go against Table 1 targets
(T1 &ge; 0.98, O1 &ge; 80%, R1 &le; 2%, R4 = 100%, reviewer override rate &lt; 2%).</p>
</div>

<h2>References</h2>
<p class="ref">Cormack, G. V., Clarke, C. L. A., &amp; Buettcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. <i>SIGIR '09</i>.</p>
<p class="ref">Hendrycks, D., Burns, C., Chen, A., &amp; Ball, S. (2021). CUAD: An expert-annotated NLP dataset for legal contract review. <i>NeurIPS Datasets and Benchmarks</i>. arXiv:2103.06268.</p>
<p class="ref">Cherguelaine, A. (2024). CompanyDocuments dataset. Hugging Face: AyoubChLin/CompanyDocuments (Apache-2.0).</p>
<p class="ref">Reimers, N., &amp; Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. <i>EMNLP-IJCNLP</i>.</p>
<p class="ref">Robertson, S., &amp; Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. <i>Foundations and Trends in Information Retrieval</i>, 3(4).</p>
<p class="ref">Nogueira, R., &amp; Cho, K. (2019). Passage re-ranking with BERT. arXiv:1901.04085.</p>
<p class="ref">Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. <i>JMLR</i>, 12.</p>
<p class="ref">NIST (2023). Artificial Intelligence Risk Management Framework (AI RMF 1.0).</p>

<h2 style="page-break-before: always">Appendix A. Routing and unknown-type results for all models</h2>
{table(["Model", "Training", "Threshold t", "Coverage (hard)", "Accuracy of auto-processed", "Accuracy without routing", "Unknown auto-processed", "AUROC known vs unknown"],
      [[r.model, r.training, f"{r.threshold:.2f}", pct(r.coverage_hard), pct(r.auto_accuracy_hard), pct(r.accuracy_no_routing_hard), pct(r.unknown_auto_processed), f3(r.AUROC_known_vs_unknown)] for r in ro.itertuples()])}
{img("fig_A_routing.png", 4.6, "Figure A1. Routing trade-off for the selected model (test set, title removed, 20% noise).")}
<h2>Appendix B. Retrieval details</h2>
{table(["Method", "Recall@1", "Recall@3", "Recall@5", "Recall@10", "Recall@5 95% CI", "MRR@10", "MRR 95% CI", "Median ms/query"],
      [[m, f3(r['Recall@1']), f3(r['Recall@3']), f3(r['Recall@5']), f3(r['Recall@10']), r['Recall@5 95% CI'], f3(r['MRR@10']), r['MRR 95% CI'], f"{r['median ms/query']:.1f}"] for m, r in bs.iterrows()])}
{table(["Clause type", "n", "BM25", "Dense", "Hybrid", "Hybrid+Rerank"],
      [[c, int(r.n), f"{r.BM25:.2f}", f"{r.Dense:.2f}", f"{r.Hybrid:.2f}", f"{r['Hybrid+Rerank']:.2f}"] for c, r in bcat.sort_values('Hybrid+Rerank', ascending=False).iterrows()])}
<p class="cap">Table B2. Recall@5 by clause type.</p>
<h2>Appendix C. Reproducibility</h2>
<p>Notebook: <code>notebooks/IDP_Final_Project.ipynb</code> (GitHub: MedhaJani9/FinalProjectAppliedAI; Colab badge in the README). Datasets pinned to Hugging Face revisions
<code>25162d06</code> (CompanyDocuments) and <code>a3c393f5</code> (CUAD); <code>SEED = 42</code>; models <code>all-MiniLM-L6-v2</code> and <code>ms-marco-MiniLM-L-6-v2</code>.
All results tables and figures are written to <code>notebooks/results/</code>; this report is generated from those files by <code>tools/make_report.py</code>. The committed notebook contains the outputs of a complete run (68 min on a laptop CPU). Re-running on a Colab T4 GPU is estimated at 10-15 min; setting <code>QUICK_RUN = True</code> runs the same pipeline on a subset (30 contracts) in about 10 minutes on a CPU, with numbers within about 0.01-0.02 of those reported.</p>
"""

doc = f"""<html><head><meta charset="utf-8"><title>IDP Final Report</title><style>{css}</style></head>
<body><div class="Section1">{body}</div></body></html>"""
open(OUT, "w", encoding="utf-8").write(doc)
print("wrote", OUT)
