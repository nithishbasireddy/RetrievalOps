import os
import unicodedata
from pathlib import Path

import pytest

from retrievalops.config import DatasetConfig
from retrievalops.datasets import load_dataset

REPO = Path(__file__).resolve().parent.parent
LBR = Path(os.environ.get("LBR_PATH", REPO.parent / "datasets" / "legalbenchrag"))


def test_local_legal_loads_all_documents():
    ds = load_dataset(DatasetConfig(name="local_legal", path=str(REPO / "data")))
    assert len(ds.documents) == 5
    assert len(ds.queries) == 10
    assert all(d.text.strip() for d in ds.documents)
    assert all(q.reference_answer for q in ds.queries)


@pytest.mark.skipif(not LBR.exists(), reason="LegalBench-RAG not downloaded")
def test_legalbench_rag_spans_match_answers():
    import json

    ds = load_dataset(DatasetConfig(name="legalbench_rag", path=str(LBR)))
    assert len(ds.queries) == 6889
    docs = {d.doc_id: d.text for d in ds.documents}
    # every gold span lies inside its document and equals the stored answer text
    for subset in ["contractnli", "cuad", "maud", "privacy_qa"]:
        tests = json.loads((LBR / "benchmarks" / f"{subset}.json").read_text())["tests"]
        for t in tests:
            for s in t["snippets"]:
                text = docs[unicodedata.normalize("NFC", s["file_path"])]
                a, b = s["span"]
                assert 0 <= a < b <= len(text)
                assert text[a:b] == s["answer"]


@pytest.mark.skipif(not LBR.exists(), reason="LegalBench-RAG not downloaded")
def test_lbr_mini_matches_reference_protocol():
    ds = load_dataset(DatasetConfig(name="legalbench_rag", path=str(LBR), sampling="lbr_mini"))
    assert len(ds.queries) == 4 * 194
    used = {s.doc_id for q in ds.queries for s in q.gold_spans}
    assert {d.doc_id for d in ds.documents} == used
    again = load_dataset(DatasetConfig(name="legalbench_rag", path=str(LBR), sampling="lbr_mini"))
    assert [q.qid for q in again.queries] == [q.qid for q in ds.queries]


@pytest.mark.skipif(not LBR.exists(), reason="LegalBench-RAG not downloaded")
def test_query_file_replaces_queries_keeps_corpus(tmp_path):
    import json

    full = load_dataset(DatasetConfig(name="legalbench_rag", path=str(LBR)))
    doc = full.documents[0]
    subset = doc.doc_id.split("/")[0]
    qf = tmp_path / "q.json"
    qf.write_text(json.dumps({"tests": [
        {"qid": "s/0", "subset": subset, "query": "hello?", "snippets": [{"file_path": doc.doc_id, "span": [0, 10]}]}
    ]}))
    ds = load_dataset(DatasetConfig(name="legalbench_rag", path=str(LBR), query_file=str(qf)))
    assert [q.qid for q in ds.queries] == ["s/0"]
    assert [d.doc_id for d in ds.documents] == [d.doc_id for d in full.documents]


def test_span_benchmark_discovers_subsets_and_keeps_spans(tmp_path):
    import json

    from retrievalops.config import DatasetConfig
    from retrievalops.datasets import load_dataset

    for sub, text in (("qasper", "Title\n\nAbstract\n\nWe use the Books corpus."), ("squad", "Paris\n\nParis is big.")):
        (tmp_path / "corpus" / sub).mkdir(parents=True)
        (tmp_path / "corpus" / sub / "d.txt").write_text(text)
        i = text.index(text.split("\n\n")[-1])
        (tmp_path / "benchmarks").mkdir(exist_ok=True)
        (tmp_path / "benchmarks" / f"{sub}.json").write_text(json.dumps({"tests": [
            {"query": "q", "snippets": [{"file_path": f"{sub}/d.txt", "span": [i, len(text)]}]}]}))
    ds = load_dataset(DatasetConfig(name="span_benchmark", path=str(tmp_path)))
    assert ds.name == "span_benchmark"
    assert sorted({q.subset for q in ds.queries}) == ["qasper", "squad"]
    docs = {d.doc_id: d.text for d in ds.documents}
    q = next(q for q in ds.queries if q.subset == "squad")
    s = q.gold_spans[0]
    assert docs[s.doc_id][s.start : s.end] == "Paris is big."
    with pytest.raises(ValueError):
        load_dataset(DatasetConfig(name="span_benchmark", path=str(tmp_path), subsets=["cuad"]))
