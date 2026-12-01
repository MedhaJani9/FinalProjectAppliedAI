import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Arial", "text.color": "black"})
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(13, 7.1))
ax.set_xlim(0, 130); ax.set_ylim(-5, 66); ax.axis("off")

C = {"in": "#E8EEF7", "ml": "#DCEFE0", "llm": "#FCE9D6", "human": "#F7DCDC", "store": "#ECE6F5", "ctl": "#F2F2F2"}
def box(x, y, w, h, title, sub, color, tag=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=color, ec="black", lw=1.1))
    ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontsize=9.5, weight="bold")
    ax.text(x + w / 2, y + h - 5.6, sub, ha="center", va="top", fontsize=7.4, linespacing=1.25)
    if tag:
        ax.text(x + w - 0.6, y + 0.6, tag, ha="right", va="bottom", fontsize=6.8, color="black", style="italic", weight="bold")
def arrow(x1, y1, x2, y2, label=None, style="-|>", ls="-", lx=0, ly=1.2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12, lw=1.2, color="black", ls=ls))
    if label: ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, ha="center", fontsize=7, color="black")

# Row 1: document intake pipeline
box(1, 44, 17, 15, "1. Intake", "email / scanner / ERP\nPDF, images, text\nauth + virus scan", C["in"])
box(22, 44, 17, 15, "2. Parse / OCR", "pypdf text layer;\nOCR for scans\n(Tesseract / cloud OCR)", C["in"], "PROPOSED")
box(43, 44, 20, 15, "3. Doc-type classifier", "char-n-gram TF-IDF + LR\n(noise-augmented)\n+ confidence score", C["ml"], "BUILT: A")
box(67, 44, 20, 15, "4. Field extraction", "templates: regex rules\nfree text: RAG + LLM\n-> JSON + evidence quote", C["llm"], "BUILT: C1/C2")
box(91, 44, 17, 15, "5. Validation", "JSON schema, totals =\nsum(qty x price),\nIDs exist in ERP", C["ctl"], "PROPOSED")
box(112, 44, 17, 15, "6. ERP / DMS", "approved records\n+ document store\n(with ACL tags)", C["store"])

arrow(18.8, 51.5, 21.2, 51.5); arrow(39.8, 51.5, 42.2, 51.5)
arrow(63.8, 51.5, 66.2, 51.5); arrow(87.8, 51.5, 90.2, 51.5); arrow(108.8, 51.5, 111.2, 51.5)

# Human review
box(55, 24, 36, 12, "Human review queue", "low confidence (< t)  |  unknown document type\nfailed validation  |  every LLM field in pilot", C["human"], "BUILT: A.3/A.4 routing")
arrow(53, 43.6, 62, 36.6, "conf < t or unknown type", lx=-9, ly=0)
arrow(99, 43.6, 86, 36.6, "fail", lx=4, ly=0.5)
arrow(91.6, 30, 114, 43.6, "corrected", lx=5, ly=-2)

# Row 3: search / QA (question flows left->right; indexed documents come down from the ERP/DMS on the right)
box(1, 4, 20, 14, "Analyst / clerk", "asks a question;\nreads answer +\nclicks citations", C["human"])
box(27, 4, 26, 14, "Hybrid retrieval", "BM25 + dense, RRF (k=60)\n-> cross-encoder rerank\nACL filter BEFORE ranking", C["ml"], "BUILT: B")
box(59, 4, 26, 14, "Grounded answer (LLM)", "answer only from top-5\npassages, cite [n];\nabstain if not found", C["llm"], "PROPOSED (C2 tested)")
box(105, 4, 24, 14, "Chunk + index", "200-word chunks\nBM25 + MiniLM embeddings\nper-document ACL tags", C["store"], "BUILT: B")
arrow(21.8, 11, 26.2, 11, "question", ly=1.5)
arrow(53.8, 11, 58.2, 11)
ax.plot([72, 72, 11, 11], [3.4, 0.8, 0.8, 3.0], color="black", lw=1.2)
arrow(11, 1.5, 11, 3.4); ax.text(42, 1.4, "answer + citations", ha="center", fontsize=7)
arrow(124, 43.6, 124, 18.6, "indexed docs", lx=-5, ly=0)
ax.plot([110, 110, 40, 40], [18.6, 21.5, 21.5, 19.5], color="black", lw=1.2, ls="--")
arrow(40, 20.2, 40, 18.6); ax.text(75, 22.3, "candidate chunks", ha="center", fontsize=7)

# Cross-cutting
ax.add_patch(FancyBboxPatch((1, 61), 128, 4, boxstyle="round,pad=0.2", fc="#FFFFFF", ec="#999", lw=0.8, ls="--"))
ax.text(65, 63, "Cross-cutting: role-based access control  |  encryption at rest/in transit  |  audit log of every prediction & edit  |  "
        "monitoring (confidence drift, review rate, latency, cost)  |  PII redaction before external LLM calls", ha="center", va="center", fontsize=7.3)

# Legend
for i, (k, lab) in enumerate([("ml", "classical ML / neural model"), ("llm", "foundation model (LLM)"), ("human", "human in the loop"),
                               ("store", "data store"), ("ctl", "deterministic control")]):
    ax.add_patch(FancyBboxPatch((1 + i * 26, -4.5), 2.2, 2.2, boxstyle="round,pad=0.1", fc=C[k], ec="black", lw=0.8))
    ax.text(4.2 + i * 26, -3.4, lab, va="center", fontsize=7.3)
plt.savefig(sys.argv[1], dpi=200, bbox_inches="tight", facecolor="white")
print("saved", sys.argv[1])
