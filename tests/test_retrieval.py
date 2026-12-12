from contextual_rag.retrieval import (
    BM25,
    HashingEmbedder,
    dense_search,
    reciprocal_rank_fusion,
    tokenize,
)


def test_tokenize_drops_case_and_stopwords():
    assert tokenize("The Error E1234 in Parser") == ["error", "e1234", "parser"]


def test_bm25_finds_exact_term():
    bm25 = BM25()
    bm25.add(["cats sit on mats", "dogs chase cats", "parser error E1234"])
    assert bm25.search("E1234")[0][0] == 2
    assert BM25().search("anything") == []


def test_dense_search_prefers_shared_words():
    emb = HashingEmbedder(256)
    matrix = emb.embed(["solar panels make electricity", "green tea brewing guide"])
    assert dense_search(matrix, emb.embed(["solar electricity"])[0], 1)[0][0] == 0


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "c"]])
    assert fused[0][0] == "b"
    assert {item for item, _ in fused} == {"a", "b", "c"}
