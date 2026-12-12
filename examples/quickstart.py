"""Index three notes and query them (the ask step needs ANTHROPIC_API_KEY)."""

from contextual_rag import ContextualRAG

NOTES = {
    "refunds.md": "Refunds are issued within 14 days. Downloaded e-books are non-refundable.",
    "shipping.md": "Orders ship in 2 business days. Express code EXP-24 arrives next day.",
    "support.md": "Support is open Monday to Friday, 9am to 5pm GMT, by chat or email.",
}

rag = ContextualRAG(contextual=False)  # set True to add Claude-written chunk context
for doc_id, text in NOTES.items():
    rag.add_document(doc_id, text)

for hit in rag.search("what does EXP-24 mean?", k=2):
    print(f"{hit.score:.4f}  {hit.chunk.id}  bm25 #{hit.bm25_rank}  dense #{hit.dense_rank}")

print(rag.ask("Can I get a refund for an e-book I already downloaded?").text)
