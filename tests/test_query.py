from contextual_rag import ContextualRAG
from contextual_rag.query import HyDE, MultiQuery


class CannedLLM:
    def __init__(self, reply):
        self.reply = reply

    def complete(self, system, prompt, *, cache_prefix=None, effort=None, max_tokens=16000):
        return self.reply


def test_multi_query_strips_markers_and_duplicates():
    expand = MultiQuery(CannedLLM("1. brew green tea\n- green tea temperature\n- green tea temperature"))
    assert expand("tea heat") == ["tea heat", "brew green tea", "green tea temperature"]


def test_hyde_adds_passage_and_search_uses_it():
    rag = ContextualRAG(contextual=False)
    rag.add_document("tea.md", "Green tea is brewed at 80 degrees Celsius.")
    rag.add_document("solar.md", "Solar panels convert sunlight into electricity.")
    rag.query_transform = HyDE(CannedLLM("Brew green tea at 80 degrees Celsius for two minutes."))
    assert rag.search("what water heat for my drink?", k=1)[0].chunk.doc_id == "tea.md"
