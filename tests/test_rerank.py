from contextual_rag import ContextualRAG
from contextual_rag.rerank import LLMReranker, parse_scores


class ScoringLLM:
    def complete(self, system, prompt, *, cache_prefix=None, effort=None, max_tokens=16000):
        return 'Scores: {"1": 2, "2": 9, "3": "n/a"}'


def test_parse_scores_skips_bad_values():
    assert parse_scores('{"1": 3, "2": "x"}') == {1: 3.0}
    assert parse_scores("no json here") == {}


def test_reranker_reorders_hits():
    rag = ContextualRAG(contextual=False)
    for doc_id in ("a", "b", "c"):
        rag.add_document(doc_id, f"shared topic words for document {doc_id}")
    rag.reranker = LLMReranker(ScoringLLM())
    hits = rag.search("shared topic words", k=3)
    assert len(hits) == 3
    assert hits[0].chunk.doc_id != hits[1].chunk.doc_id
