from contextual_rag import ContextualRAG, split_text
from contextual_rag.cli import main

DOCS = {
    "solar.md": "Solar panels convert sunlight into electricity with photovoltaic cells.",
    "tea.md": "Green tea is brewed at 80 degrees Celsius for two minutes.",
}


class FakeLLM:
    def __init__(self):
        self.calls = []

    def complete(self, system, prompt, *, cache_prefix=None, effort=None, max_tokens=16000):
        self.calls.append((prompt, cache_prefix))
        return "Context: from an energy and food handbook." if cache_prefix else "Answer [1]"


def test_split_text_overlaps():
    chunks = split_text(" ".join(f"w{i}" for i in range(300)), size=100, overlap=20)
    assert len(chunks) > 3 and all(len(c) <= 100 for c in chunks)
    assert chunks[1].split()[0] in chunks[0].split()


def test_contextual_index_search_ask_and_reload(tmp_path):
    llm = FakeLLM()
    rag = ContextualRAG(llm)
    for doc_id, text in DOCS.items():
        rag.add_document(doc_id, text)
    assert llm.calls[0][1].startswith("<document>")
    assert rag.chunks[0].indexed_text.startswith("Context:")
    assert rag.search("green tea temperature", k=1)[0].chunk.doc_id == "tea.md"
    answer = rag.ask("How hot should green tea water be?")
    assert answer.text == "Answer [1]" and '<source id="1"' in llm.calls[-1][0]
    rag.save(tmp_path / "idx")
    loaded = ContextualRAG.load(tmp_path / "idx", llm)
    assert [c.context for c in loaded.chunks] == [c.context for c in rag.chunks]


def test_cli_index_and_search(tmp_path, capsys):
    (tmp_path / "notes.md").write_text("Rust frees memory through ownership, not garbage collection.")
    idx = str(tmp_path / "idx")
    assert main(["--index-dir", idx, "index", str(tmp_path), "--no-context"]) == 0
    assert main(["--index-dir", idx, "search", "rust ownership memory", "-k", "1"]) == 0
    out = capsys.readouterr().out
    assert "indexed 1 files" in out and "notes.md#0" in out
