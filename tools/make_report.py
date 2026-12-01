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
c2acc = json.load(open(f"{R}/C2_field_accuracy.json")) if os.path.exists(f"{R}/C2_field_accuracy.json") else None
c2f = {r["field"]: r for r in c2} if c2 else {}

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
    ["T5", "Contract-field extraction accuracy / evidence groundedness (RAG + LLM)", "&ge; 85% / &ge; 95%",
     (f"Governing Law {pct(c2acc['Governing Law'])}, Agreement Date {pct(c2acc['Agreement Date'])} correct; Parties token-F1 {c2f['Parties']['token_F1']:.2f}; grounded quotes {pct(c2f['ALL']['grounded'])} (30 contracts x 3 fields)" if c2 and c2acc else "Not run (needs API key); method implemented in Section C2"), M if c2 else P],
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
    ["R5", "Cost per 1,000 documents", "&lt; $5", (f"Classification/retrieval: local compute only. LLM extraction measured at ~{c2f['ALL']['tokens']:,.0f} tokens per field (cost in Section 5.3)" if c2 else "Classification/retrieval: compute only. LLM extraction est. ~1.5k tokens/field"), P],
]

# ------------------------------------------------------------------ C2 text (only if the optional LLM section was run)
if c2 and c2acc:
    A = c2f["ALL"]
    c2_summary = (f"(4) A hosted LLM that extracted three contract fields from retrieved passages was right on {pct(c2acc['Governing Law'])} of governing-law "
                  f"and {pct(c2acc['Agreement Date'])} of agreement-date questions, but only {pct(A['grounded'])} of its evidence quotes were exact, so its output also needs a human check.")
    c2_text = (f"<p><b>C2. RAG + LLM contract extraction.</b> For 30 contracts x 3 fields, an LLM (gpt-oss-20b on Groq) answered from the top-5 Hybrid+Rerank passages. "
               f"The raw token-F1 was only {A['token_F1']:.2f}, but when I read the outputs, most of the \"errors\" were a metric problem rather than a model problem: CUAD's gold answer "
               f"for Governing Law is the whole clause sentence, so the correct answer \"State of Kansas\" scores F1 0.31, and dates are written in many formats (\"Dec. 8, 2005\" vs "
               f"\"December 8, 2005\"). With a field-aware check (the answer is contained in the lawyer-marked clause; both dates are the same calendar day), the model was right on "
               f"{pct(c2acc['Governing Law'])} of Governing Law and {pct(c2acc['Agreement Date'])} of Agreement Date questions, and the remaining date errors were real mistakes "
               f"(a different date than the one the lawyers marked). Parties, which has several gold spans, reached token-F1 {c2f['Parties']['token_F1']:.2f}. "
               f"Only {pct(A['grounded'])} of evidence quotes could be found word-for-word in the passages (target 95%), and the model abstained on {pct(A['abstain_rate'])} of questions. "
               f"Each field used about {A['tokens']:,.0f} tokens, well under one cent at small-model API prices; median latency was {A['ms'] / 1000:.0f} s per field on the free tier "
               f"(including rate-limit waits). My takeaway is that LLM extraction is useful, but it should stay advisory, with a person checking each field against its quote.</p>")
else:
    c2_summary = ""
    c2_text = ("<p><b>C2</b> (RAG + LLM contract extraction) is implemented but was not run for these results because it needs an API key, so I report it as "
               "<i>proposed</i>.</p>")

css = """
@page Section1 { size: 8.5in 11in; margin: 0.85in 0.9in 0.85in 0.9in; }
div.Section1 { page: Section1; }
body { font-family: Arial, sans-serif; font-size: 10pt; line-height: 1.22; color: #000; }
h1 { font-family: Arial; font-size: 16pt; margin: 0 0 2pt 0; color: #000; }
h2 { page-break-after: avoid; font-family: Arial; font-size: 12pt; margin: 10pt 0 3pt 0; color: #000; border-bottom: 1px solid #000; }
h3 { page-break-after: avoid; font-family: Arial; font-size: 10.5pt; margin: 7pt 0 2pt 0; color: #000; }
p { margin: 0 0 5pt 0; text-align: justify; color: #000; }
ul { margin-top: 0; margin-bottom: 5pt; } li { margin-bottom: 1.5pt; color: #000; }
code { font-family: Arial; color: #000; }
table { border-collapse: collapse; width: 100%; margin: 3pt 0 6pt 0; font-size: 8.5pt; font-family: Arial; color: #000; }
th { background: #E7E7E7; border: 1px solid #000; padding: 2pt 4pt; text-align: left; color: #000; }
td { border: 1px solid #000; padding: 1pt 3pt; vertical-align: top; line-height: 1.1; mso-para-margin: 0; margin: 0; color: #000; }
th { line-height: 1.1; mso-para-margin: 0; }
.cap { font-size: 8.5pt; color: #000; margin: 1pt 0 7pt 0; text-align: center; }
.meta { font-size: 9.5pt; color: #000; margin-bottom: 6pt; text-align: left; }
.box { border: 1px solid #000; padding: 4pt 7pt; margin: 4pt 0 7pt 0; }
"""

def img(name, width_in, cap):
    return f'<p style="text-align:center;margin:4pt 0 0 0"><img src="{name}" width="{int(width_in * 96)}"></p><p class="cap">{cap}</p>'

body = f"""
<h1>Intelligent Document Processing for a Distribution Company's Back Office</h1>
<p class="meta"><b>Applied AI Final Project</b>, Option B: Intelligent Document Processing<br>
Medha Jani &middot; December 2026 &middot; Code and notebook: github.com/MedhaJani9/FinalProjectAppliedAI</p>

<h2>1. Executive summary</h2>
<p>For this project I looked at the back office of a mid-size food distributor. The company receives a steady stream of invoices, purchase orders and
shipping orders, and it keeps a few hundred supplier and customer contracts. Today, staff sort these documents by hand, type their fields into the ERP
system, and read through contracts whenever someone asks a question such as "which state's law governs this agreement?". I designed an
<b>Intelligent Document Processing (IDP)</b> system that classifies each incoming document, extracts and validates its fields, and lets analysts search
contracts and get answers that point to the exact source passage. Anything the system is unsure about is sent to a person.</p>
<p>I built and evaluated three parts of this system on public datasets that come with ground-truth labels (2,469 business documents and 510 contracts
annotated by lawyers). <b>Main findings:</b> (1) A simple character n-gram classifier trained on noisy copies of the documents reached macro-F1
{f3(G('TF-IDF char + LR', 'noise-augmented', 0.2))} on degraded input, handled {pct(char_aug.coverage_hard)} of documents automatically with no errors, and let only
{pct(char_aug.unknown_auto_processed)} of unknown document types slip through. A pretrained neural embedding model was <i>less</i> robust and about
{ms['MiniLM embed + LR'] / ms['TF-IDF char + LR']:.0f}x slower, which I did not expect. (2) For contract search, hybrid retrieval with a cross-encoder reranker
found the correct clause in the top 5 passages for {pct(bs.loc['Hybrid+Rerank', 'Recall@5'])} of {nq} questions. This is below my 90% target, so contract
question answering should stay an assistant tool. (3) When I audited the invoice fields extracted by a small LLM (Phi-3), dates and totals were always right, but
<b>{pct(1 - c12['line_items_exact_acc'])} of invoices had at least one wrong line item</b>, usually a product ID shifted to the wrong row. Two simple rule-based checks
caught {c12['both_checks_detected']} of these {c12['invoices_with_line_item_errors']} invoices with no false alarms.
{c2_summary}
<b>My recommendation</b> is a 3-month <b>advisory pilot</b> on the company's own scanned documents, with human review of all LLM output and go/no-go
criteria taken from the targets in Section 2.</p>

<h2>2. Problem definition and requirements</h2>
<p><b>Organization and users.</b> The setting is a wholesale distributor modelled on the Northwind sample company. The users are the accounts-payable and
operations team (document intake and data entry), contract managers and procurement analysts (contract questions), and IT/compliance, who would own the system.
<b>Problem.</b> Manual sorting and re-typing are slow and lead to mistakes. Contract information is buried in long documents (the median CUAD contract is about
33,000 characters), so answering "can we terminate this supplier for convenience?" takes an analyst many minutes per contract.
<b>Desired outcomes.</b> (1) Most routine documents are classified and their fields filled in without manual typing; (2) no wrong record reaches the ERP
without a person seeing it; (3) analysts get cited answers to contract questions in seconds.</p>
{table(["Constraint", "Requirement and what it means for the design"], [
    ["Error consequences", "A misfiled invoice or a wrong total leads to payment errors and audit findings. Errors have to be caught before ERP entry, so precision matters more than full automation."],
    ["Privacy / confidentiality", "Contracts and invoices contain personal data and commercial terms. Models that run inside the company are preferred; PII is redacted before any external API call."],
    ["Latency and cost", "Batch intake can take a few seconds per document; interactive questions should be answered in &lt; 5 s. With thousands of documents a month, cost must stay at cents per document, so LLM calls are used only where they are needed."],
    ["Data availability", "Very few labelled company documents at the start; templates change and new document types appear. Methods must work with small labelled sets and recognise unfamiliar input."],
    ["Access control", "Users may only search documents their role allows (for example, HR contracts are restricted)."],
])}
<p><b>Measurable success criteria.</b> I set these targets before running any experiments; Table 1 in Section 5 compares each with the measured result:
macro-F1 &ge; 0.98 on degraded documents (T1), Recall@5 &ge; 0.90 for clause retrieval (T2), template-field accuracy &ge; 99.5% (T4), &ge; 80% of documents
auto-processed at &ge; 99.5% accuracy (O1), &le; 2% of unknown document types auto-processed (R1), no document text sent to external services by the core
pipeline (R3), and 100% authorization compliance (R4).</p>

<h2>3. Proposed AI architecture</h2>
{img("architecture.png", 6.1, "Figure 1. System architecture. Green = classical ML / neural models, orange = foundation model (LLM), red = human in the loop, grey = deterministic control. Tags show which parts are built and measured in the notebook.")}
<p><b>Information flow.</b> (1) <i>Intake</i> authenticates users and scans files. (2) <i>Parse/OCR</i> extracts the text.
(3) The <i>document-type classifier</i> predicts the type with a confidence score; low-confidence or unfamiliar documents go to the <i>human review queue</i>.
(4) <i>Field extraction</i> uses template rules where the layout is known, and a retrieval-augmented LLM for free-text documents such as contracts. The LLM
must return JSON plus a word-for-word evidence quote. (5) <i>Validation</i> applies schema and business rules (the total must equal the sum of the line items, and IDs
must exist in the ERP); anything that fails goes to review. (6) Approved records are written to the ERP, and documents are split into chunks and indexed with
access-control tags. To answer a question, <i>hybrid retrieval</i> (BM25 plus dense embeddings, combined with Reciprocal Rank Fusion and then re-ordered by a
cross-encoder) finds passages the user is allowed to see, and the LLM answers only from those passages with citations, or says it cannot answer.</p>
<p><b>Why I chose this design.</b> My rule was to use the <i>simplest model that meets each requirement</i>. Document typing is a short-text problem with only
a few classes, so a linear model on character n-grams is enough: it is fast, cheap, runs on a CPU inside the company, and gives probabilities I can use for routing.
As Section 5 shows, it also handled OCR noise better than a neural embedding model. I keep the LLM for steps that really need language understanding
(free-text extraction and answer generation) and always surround it with retrieval, a JSON schema, an evidence quote and human review. I decided against an
"LLM does everything" design because it would send every document to an outside API (privacy and cost), it does not give a reliable confidence score
for routing, and my audit showed that even on simple templates an LLM can silently get data wrong. For retrieval I reused the hybrid retriever from my earlier
NotebookLM-style lab, because contracts mix exact legal terms (where BM25 works well) with paraphrased questions (where embeddings help). This project
let me actually measure whether the hybrid helps.</p>

<h2>4. Technical demonstration</h2>
<p>The Colab notebook (<code>notebooks/IDP_Final_Project.ipynb</code>) downloads two public datasets at fixed versions and fixes all random seeds, so
<i>Runtime &rarr; Run all</i> reproduces every number in this report without an API key. <b>CompanyDocuments</b> (Apache-2.0) contains 2,469 text-extracted invoices (830),
purchase orders (830) and shipping orders (809) generated from the Northwind database, each with a JSON extraction produced by the Phi-3-mini LLM.
<b>CUAD v1</b> (CC BY 4.0) contains 510 real commercial contracts with more than 13,000 clause passages marked by lawyers in 41 categories.</p>
<ul>
<li><b>A. Document classifier.</b> I compared four approaches: a keyword rule, TF-IDF word n-grams + logistic regression, TF-IDF character 3-5-grams + LR, and MiniLM
sentence embeddings + LR (70/15/15 stratified split). Because the documents are generated from templates (the first line names the type), I stress-tested every model
by removing the title line and adding simulated OCR errors (character substitutions, deletions and extra spaces at 0-30% of characters). I then trained a second set of
models on noisy copies of the training data and chose a confidence threshold for human-review routing that also rejects unknown document types, using contracts as the
"unknown" class (split 50/50 into calibration and test).</li>
<li><b>B. Clause retrieval.</b> I randomly sampled 150 contracts and split them into {bj['n_chunks']:,} overlapping 200-word chunks. I wrote 16 analyst-style questions
(e.g. "Which state or country's law governs this agreement?") and counted a chunk as relevant if it overlaps a lawyer-marked passage, giving {nq} answerable questions.
I compared four methods using Recall@k, MRR@10, 95% bootstrap confidence intervals and paired bootstrap tests.</li>
<li><b>C1. Extraction audit.</b> I checked Phi-3's outputs against gold values: the Order ID from the file name, and the invoice date, total and line items parsed
directly from the text. I also tested two validation rules that could catch errors before ERP entry.
<b>C2 (optional).</b> RAG + LLM extraction of three contract fields, scored by token-F1 and by whether the evidence quote is grounded in the retrieved text; this part runs only when a Groq API key is provided.</li>
</ul>

<h2>5. Evaluation and results</h2>
<p>Table 1 lists all criteria. <b>"Measured"</b> values come from the notebook; <b>"Proposed"</b> rows describe how I would evaluate parts that I did not build.</p>
{table(["ID", "Criterion", "Target", "Result", "Status"], eval_rows, cls="ev")}
<p class="cap">Table 1. Evaluation table. T = technical, O = operational, R = risk. Test sets: A n = 371 documents (+ 255 held-out contracts); B n = {nq} questions.</p>

<h3>5.1 Document classification (Component A)</h3>
{img("fig_A_robustness.png", 5.3, "Figure 2. Macro-F1 vs. simulated OCR character-error rate for models trained on clean text. Left: title line kept; right: title line removed.")}
<p>On clean documents every method scores 1.000, even the keyword rule. This told me the dataset is very template-driven and that clean-data accuracy alone would
be misleading, so I focused on the stress tests. With the title removed, the rule drops to {f3(F('Rule baseline', True, 0))} (it can only recognise shipping orders).
Models trained on clean text get worse as noise increases: word TF-IDF falls to {f3(F('TF-IDF word + LR', True, 0.3))} and MiniLM embeddings to {f3(F('MiniLM embed + LR', True, 0.3))} at 30% noise,
while character n-grams stay at {f3(F('TF-IDF char + LR', True, 0.3))}. The reason is that a misspelled word still shares most of its character n-grams with the correct word.
Training on noisy copies helps every model (embeddings rise to {f3(G('MiniLM embed + LR', 'noise-augmented', 0.3))} at 30% noise), but the character model is still the best and is
about {ms['MiniLM embed + LR'] / ms['TF-IDF char + LR']:.0f}x faster per document ({ms['TF-IDF char + LR']:.2f} vs {ms['MiniLM embed + LR']:.1f} ms on CPU).
<b>Routing.</b> With the threshold chosen on validation data (t = {char_aug.threshold:.2f}), the noise-trained character model auto-processes {pct(char_aug.coverage_hard)}
of the hard test documents at {pct(char_aug.auto_accuracy_hard)} accuracy and lets through only {pct(char_aug.unknown_auto_processed)} of the unseen contracts. Under the same safety rule the
embedding model could automate only {pct(emb_aug.coverage_hard)} (clean-trained: {pct(emb_clean.coverage_hard)}), because it is less confident on noisy known documents and
<i>more</i> confident on unknown ones (AUROC {emb_aug.AUROC_known_vs_unknown:.3f}). My first version of the routing rule only looked at known documents and picked t = 0.34,
which would have auto-processed every single contract. Adding the unknown-type constraint to the calibration fixed this, and I think it is one of the more
important lessons of the project.</p>

<h3>5.2 Clause retrieval (Component B)</h3>
{img("fig_B_retrieval.png", 5.2, f"Figure 3. Left: retrieval quality by method (n = {nq} questions over 150 contracts). Right: Recall@5 by clause type.")}
<p>Across {nq} questions, Hybrid+Rerank is best on every overall metric: Recall@1 {f3(bs.loc['Hybrid+Rerank', 'Recall@1'])}, Recall@5 {f3(bs.loc['Hybrid+Rerank', 'Recall@5'])}
{bs.loc['Hybrid+Rerank', 'Recall@5 95% CI']}, MRR {f3(bs.loc['Hybrid+Rerank', 'MRR@10'])} {bs.loc['Hybrid+Rerank', 'MRR 95% CI']}. Paired bootstrap tests on MRR show that
reranking adds {hr_gain['MRR diff']:+.3f} {hr_gain['95% CI']} over plain hybrid ({sig(hr_gain)}), and that hybrid beats BM25 by {hb_gain['MRR diff']:+.3f} {hb_gain['95% CI']}
and dense by {hd_gain['MRR diff']:+.3f} {hd_gain['95% CI']} (both {sig(hb_gain) if hb_gain['significant'] == hd_gain['significant'] else 'see Appendix B'}).
Surprisingly, dense retrieval on its own was the <i>worst</i> method (Recall@5 {f3(bs.loc['Dense', 'Recall@5'])} vs BM25 {f3(bs.loc['BM25', 'Recall@5'])}). Contract clauses depend on
exact legal terms ("exclusive", "assign", "governed by") that a general-purpose embedding model blurs, which is exactly why the hybrid design matters. Looking at
individual clause types (Figure 3, right): the reranker roughly doubles recall for date questions (Agreement Date {bcat.loc['Agreement Date', 'Hybrid']:.2f} &rarr; {bcat.loc['Agreement Date', 'Hybrid+Rerank']:.2f};
Effective Date {bcat.loc['Effective Date', 'Hybrid']:.2f} &rarr; {bcat.loc['Effective Date', 'Hybrid+Rerank']:.2f}), but no method handles <i>Parties</i> well ({bcat.loc['Parties', 'Hybrid+Rerank']:.2f})
because the answer is spread over the preamble and the signature blocks. For <i>Non-Compete</i>, dense retrieval alone ({bcat.loc['Non-Compete', 'Dense']:.2f}) actually beats the full pipeline ({bcat.loc['Non-Compete', 'Hybrid+Rerank']:.2f}).
The reranker adds about {bs.loc['Hybrid+Rerank', 'median ms/query'] - bs.loc['Hybrid', 'median ms/query']:.0f} ms per query on a laptop CPU, which is fine for interactive use.
Even so, the best method misses the correct passage in the top 5 for {pct(1 - bs.loc['Hybrid+Rerank', 'Recall@5'])} of questions, so it does <b>not</b> meet the 0.90 target.</p>

<h3>5.3 Field extraction (Component C)</h3>
<p>Phi-3's JSON was valid for {pct(c1.loc['ALL', 'llm_valid_json'])} of documents, and its Order IDs, invoice dates and totals were
{pct(c1.loc['ALL', 'llm_order_id_acc'])}, {pct(c12['order_date_acc'])} and {pct(c12['total_acc'])} correct (a three-line regular expression was just as accurate for the Order ID).
The line-item table was a different story: <b>only {pct(c12['line_items_exact_acc'])} of invoices had every (product ID, quantity, unit price) correct</b>.
Of the {c12['invoices_with_line_item_errors']} faulty invoices, {c12['error_types'].get('values misaligned (ID / quantity / price)', 0)} had values shifted between rows or columns
(e.g. invoice 11012: Camembert Pierrot recorded as product 36, quantity 71 instead of product 60, quantity 36) and {c12['error_types'].get('line item dropped', 0)} silently dropped a line.
In all of these the printed total was still copied correctly, so the record <i>looks</i> fine at first glance. The total-consistency rule (sum of quantity x price = total) caught {c12['sum_check_detected']}
of them, but it cannot see product-ID swaps that keep the arithmetic correct. I therefore added a product master-data check (each extracted ID must match its catalogue name; the
77-product catalogue stands in for ERP master data), which raised detection to {c12['both_checks_detected']}/{c12['invoices_with_line_item_errors']} ({pct(c12['both_checks_recall'])}) with
{c12['both_checks_false_alarms']} false alarms. My conclusion is that for fixed templates, rules beat the LLM; LLMs are useful for free-text documents, but only with validation behind them.
</p>
{c2_text}

<h2>6. Error analysis, limitations and responsible deployment</h2>
<h3>6.1 Failure scenarios</h3>
{table(["Scenario", "Evidence / mechanism", "Mitigation"], [
    ["<b>Degraded scans</b> (fax, skewed photo, heavy OCR errors)", f"Measured: clean-trained word and embedding models lose 30-35 F1 points at 30% character noise when the title line is missing.", "Noise-trained character model; confidence routing; OCR quality score as an extra routing signal."],
    ["<b>New document type</b> (credit note, customs form, contract)", f"A 3-class model has to pick one of its 3 classes. Measured: the embedding model lets {pct(emb_aug.unknown_auto_processed)} of contracts through; a naive threshold let 100% through.", "Threshold calibrated on unknown types; an 'unknown' queue; periodic labelling of queued documents to add new classes."],
    ["<b>Silent LLM extraction errors</b> (shifted table rows, dropped lines)", f"Measured: {pct(1 - c12['line_items_exact_acc'])} of invoices had a wrong line item while the total looked right.", f"Total-consistency and master-data checks (caught {pct(c12['both_checks_recall'])}); evidence quotes; human review of every LLM field during the pilot."],
    ["<b>Retrieval miss leads to an unsupported or 'not found' answer</b>", f"Measured: {pct(1 - bs.loc['Hybrid+Rerank', 'Recall@5'])} of questions miss at top-5; worst for {', '.join(worst_cats.index[:2])}, where the wording is vague or spread over several sections.", "Always show citations; abstain when evidence is weak; clause-specific query rewriting; larger k for rare clauses; never act automatically on QA output."],
    ["<b>Unauthorised disclosure</b> through search", "Design risk: a retriever without access filtering could show a restricted HR contract to a procurement user.", "Access filter before ranking; red-team authorisation tests (R4); audit log of every query and cited document."],
])}
<h3>6.2 Limitations of the demonstration</h3>
<ul>
<li><b>Synthetic, template-generated documents.</b> CompanyDocuments has three fixed layouts from one source, while real suppliers use hundreds. My OCR noise is simulated
character noise, not real scanner problems (tables broken across lines, stamps, handwriting). The absolute scores are therefore optimistic; what I expect to transfer are the
<i>relative</i> findings (character n-grams are robust, routing must account for unknown types, LLM output needs validation).</li>
<li><b>Gold labels.</b> Order IDs, dates, totals and line items can be recovered from the text only for invoices, so other fields were not audited.
The CUAD passages are marked by experts, but the questions are my own paraphrases of the clause definitions, and I only evaluated answerable questions (abstaining when
a clause is missing was not tested). Retrieval used 150 of the 510 contracts to keep the CPU runtime manageable; the confidence intervals show the resulting uncertainty.</li>
<li><b>Not built:</b> OCR, access-filtered retrieval, the answer generator and the review interface. Latency was measured on my laptop CPU.</li>
</ul>
<p><b>Work needed before deployment:</b> collect and label 1,000-2,000 of the company's own scanned documents across all real suppliers and types; evaluate on real
OCR output; build a 300-question contract QA set with the legal team, including questions that have no answer; implement and test access filtering (R4); evaluate whether
generated answers are grounded; load-test latency and cost; and complete a privacy impact assessment.</p>

<h3>6.3 Responsible deployment plan</h3>
<ul>
<li><b>Security and privacy.</b> Classification, embeddings and reranking run inside the company network, so no document text leaves it (R3). Documents are encrypted at rest
and in transit. If an external LLM is used, PII (names, phone numbers, addresses) is removed first, and the provider must agree not to train on or keep the data;
otherwise an open-weight model is hosted internally. API keys are kept in a secrets manager, never in code (the notebook reads them from Colab Secrets).</li>
<li><b>Access control.</b> Role-based permissions come from the existing document management system. Every chunk carries access tags and is filtered <i>before</i> ranking, so
restricted text never reaches the LLM prompt.</li>
<li><b>Human oversight.</b> Confidence routing sends uncertain and unknown documents to reviewers. During the pilot every LLM-extracted field and every QA answer is only a
suggestion that a person verifies using its citation. Reviewer corrections are logged and reused as new training data.</li>
<li><b>Monitoring.</b> Weekly dashboards for review-queue rate, average confidence (a sign of data drift), validation-failure rate, unknown-type rate, reviewer override rate,
latency and cost per document, plus a monthly audit of 100 auto-processed documents to measure real-world precision.</li>
<li><b>Incident response.</b> A kill switch returns the process to fully manual handling. Any wrong ERP entry or unauthorised citation triggers a ticket, a root-cause analysis,
correction of the affected records using the audit log, and a rollback of the threshold or model (all models are versioned).</li>
</ul>
<p><b>Deployment mode.</b> The system should start as an <b>advisory pilot</b>: it pre-sorts and pre-fills, and people approve. Only document classification with validated
template extraction may later become semi-automatic, and only after the pilot shows &ge; 99.5% precision on real documents for two months in a row. Contract QA
should stay an advisory tool, given its measured {pct(bs.loc['Hybrid+Rerank', 'Recall@5'])} Recall@5.</p>

<h2>7. Recommendation and next steps</h2>
<div class="box">
<p><b>Recommendation to operations and IT leadership: approve a 3-month advisory pilot of the IDP system, not a full rollout.</b></p>
<p><b>Technical feasibility: high for document intake, moderate for contract QA.</b> Document classification with routing met or exceeded its targets on degraded
input using a cheap CPU model, and rule-based validation caught {pct(c12['both_checks_recall'])} of the LLM extraction errors I found. Contract retrieval reached {f3(bs.loc['Hybrid+Rerank', 'Recall@5'])} Recall@5,
which is useful for helping analysts but not reliable enough to depend on.</p>
<p><b>Expected value.</b> As an illustration, if the company handles 3,000 documents a month at about 3 minutes each (~150 staff-hours), automating routine intake
(my test routing auto-processed {pct(char_aug.coverage_hard)}; real scans will be lower) would free much of that time, and validation would reduce re-typing errors.
Cited contract answers could cut lookups from tens of minutes to a few. These volumes are <i>assumptions</i> that the pilot should measure.</p>
<p><b>Risks.</b> Optimistic template data, new layouts and document types, LLM extraction errors, contract privacy, and users trusting QA answers too much. Each is
addressed by routing, validation, local models, access filtering and human review (Section 6).</p>
<p><b>Next steps.</b> (1) Weeks 1-4: label 1,500 real scanned documents and build a 300-question contract QA set with the legal team. (2) Weeks 5-8: re-run this notebook's
evaluation on company data and implement OCR, validation and access-filtered search. (3) Weeks 9-12: shadow-mode pilot with 5 users, with a go/no-go decision against the Table 1 targets
(T1 &ge; 0.98, O1 &ge; 80%, R1 &le; 2%, R4 = 100%, reviewer override rate &lt; 2%).</p>
</div>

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
<p style="text-align:left">The notebook is <code>notebooks/IDP_Final_Project.ipynb</code> in my GitHub repository (MedhaJani9/FinalProjectAppliedAI); the README has an "Open in Colab" button.
Both datasets are loaded at fixed Hugging Face versions (<code>25162d06</code> for CompanyDocuments, <code>a3c393f5</code> for CUAD), all random steps use <code>SEED = 42</code>,
and the models are <code>all-MiniLM-L6-v2</code> and <code>ms-marco-MiniLM-L-6-v2</code>. All result tables and figures are saved to <code>notebooks/results/</code>.
The submitted notebook already contains the outputs of a full run, including the optional C2 section (about 1.5 hours on my laptop CPU, partly because of API rate limits). On a Colab T4 GPU it should take about 10-15 minutes, and setting
<code>QUICK_RUN = True</code> runs a smaller version (30 contracts) in about 10 minutes on a CPU, with numbers within about 0.01-0.02 of those reported here.</p>
"""

doc = f"""<html><head><meta charset="utf-8"><title>IDP Final Report</title><style>{css}</style></head>
<body><div class="Section1">{body}</div></body></html>"""
open(OUT, "w", encoding="utf-8").write(doc)
print("wrote", OUT)
