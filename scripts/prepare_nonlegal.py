"""Convert non-legal QA datasets into the LegalBench-RAG layout (dataset name ``span_benchmark``).

    <out>/corpus/<subset>/<doc>.txt
    <out>/benchmarks/<subset>.json   {"tests": [{"query", "snippets": [{"file_path", "span", "answer"}]}]}

Subsets
-------
qasper  Qasper test v0.3 (Dasigi et al., 2021): questions about NLP papers, written from the title and
        abstract only, answered by annotators with evidence paragraphs from the full text.
        Document = title, abstract and every section of the paper. Gold = union over annotators of
        the evidence paragraphs (figure/table evidence, "FLOAT SELECTED", is dropped). Unanswerable
        questions and questions without text evidence are skipped.
squad   SQuAD v1.1 dev (Rajpurkar et al., 2016): paragraphs regrouped into their full Wikipedia
        articles. Gold = the sentence(s) holding any annotated answer. A seeded sample of
        ``--squad-queries`` questions is kept.

As in LegalBench-RAG, whose queries name their contract ("Consider the ... Agreement between ..."),
each query names its document, since the corpus is shared: 'Consider the research paper "<title>";
<question>' and 'Consider the Wikipedia article "<title>"; <question>'.

Usage: python scripts/prepare_nonlegal.py --qasper RAW/qasper-test-v0.3.json --squad RAW/dev-v1.1.json \
           --out ../datasets/nonlegal
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

SENT_END = re.compile(r"(?<=[.!?])\s+")


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")[:120]


def merge(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def qasper_doc(paper: dict) -> tuple[str, list[tuple[int, int]]]:
    """Document text and the (start, end) of every body paragraph (abstract included; no headings)."""
    parts: list[tuple[str, bool]] = [(paper["title"].strip(), False), ("Abstract", False),
                                     (paper["abstract"].strip(), True)]
    for sec in paper["full_text"]:
        name = (sec.get("section_name") or "").strip()
        if name:
            parts.append((name, False))
        parts.extend((p.strip(), True) for p in sec.get("paragraphs", []) if p and p.strip())
    text, paras, pos = [], [], 0
    for chunk, is_para in parts:
        if is_para:
            paras.append((pos, pos + len(chunk)))
        text.append(chunk)
        pos += len(chunk) + 2
    return "\n\n".join(text), paras


def locate(text: str, paras: list[tuple[int, int]], ev: str) -> tuple[int, int] | None:
    """Evidence must be a whole body paragraph or lie inside one (never a heading or the title)."""
    for s, e in paras:
        if text[s:e] == ev:
            return s, e
    for s, e in paras:
        i = text.find(ev, s, e)
        if i >= 0:
            return i, i + len(ev)
    return None


def convert_qasper(path: Path) -> tuple[dict[str, str], list[dict], dict[str, int]]:
    data = json.loads(path.read_text())
    docs: dict[str, str] = {}
    tests: list[dict] = []
    stats = {"questions": 0, "unanswerable_or_no_text_evidence": 0, "evidence_not_in_a_paragraph": 0}
    for pid, paper in sorted(data.items()):
        text, paras = qasper_doc(paper)
        fname = f"qasper/{_safe(pid)}.txt"
        used = False
        for qa in paper["qas"]:
            stats["questions"] += 1
            spans: list[tuple[int, int]] = []
            for ans in qa["answers"]:
                a = ans["answer"]
                if a.get("unanswerable"):
                    continue
                for ev in a.get("evidence", []):
                    ev = ev.strip()
                    if not ev or ev.startswith("FLOAT SELECTED"):
                        continue
                    hit = locate(text, paras, ev)
                    if hit is None:
                        stats["evidence_not_in_a_paragraph"] += 1
                        continue
                    spans.append(hit)
            spans = merge(spans)
            if not spans:
                stats["unanswerable_or_no_text_evidence"] += 1
                continue
            used = True
            query = f'Consider the research paper "{paper["title"].strip()}"; {qa["question"].strip()}'
            tests.append({"query": query, "qid_source": qa["question_id"],
                          "snippets": [{"file_path": fname, "span": [s, e], "answer": text[s:e]} for s, e in spans]})
        if used:
            docs[fname] = text
    stats["kept"] = len(tests)
    stats["documents"] = len(docs)
    return docs, tests, stats


def _sentence_bounds(context: str) -> list[tuple[int, int]]:
    bounds, start = [], 0
    for m in SENT_END.finditer(context):
        bounds.append((start, m.start()))
        start = m.end()
    bounds.append((start, len(context)))
    return bounds


def convert_squad(path: Path, n_queries: int, seed: int) -> tuple[dict[str, str], list[dict], dict[str, int]]:
    data = json.loads(path.read_text())["data"]
    docs: dict[str, str] = {}
    candidates: list[dict] = []
    for art in data:
        title = art["title"].replace("_", " ").strip()
        fname = f"squad/{_safe(art['title'])}.txt"
        text = title
        for para in art["paragraphs"]:
            ctx = para["context"].strip()
            off = len(text) + 2
            text = f"{text}\n\n{ctx}"
            lead = len(para["context"]) - len(para["context"].lstrip())
            sents = _sentence_bounds(ctx)
            for qa in para["qas"]:
                spans = []
                for a in qa["answers"]:
                    s = a["answer_start"] - lead
                    e = s + len(a["text"])
                    if ctx[s:e] != a["text"]:
                        continue
                    hit = [b for b in sents if b[0] < e and s < b[1]]
                    spans.append((off + hit[0][0], off + hit[-1][1]))
                spans = merge(spans)
                if spans:
                    candidates.append({"query": f'Consider the Wikipedia article "{title}"; {qa["question"].strip()}',
                                       "qid_source": qa["id"], "file_path": fname, "spans": spans})
        docs[fname] = text
    rng = random.Random(seed)
    picked = sorted(rng.sample(range(len(candidates)), min(n_queries, len(candidates))))
    tests = []
    for i in picked:
        c = candidates[i]
        tests.append({"query": c["query"], "qid_source": c["qid_source"],
                      "snippets": [{"file_path": c["file_path"], "span": [s, e], "answer": docs[c["file_path"]][s:e]}
                                   for s, e in c["spans"]]})
    used = {s["file_path"] for t in tests for s in t["snippets"]}
    docs = {k: v for k, v in docs.items() if k in used}
    return docs, tests, {"candidates": len(candidates), "kept": len(tests), "documents": len(docs)}


def write(out: Path, subset: str, docs: dict[str, str], tests: list[dict]) -> None:
    (out / "corpus" / subset).mkdir(parents=True, exist_ok=True)
    (out / "benchmarks").mkdir(parents=True, exist_ok=True)
    for fname, text in docs.items():
        (out / "corpus" / fname).write_text(text, encoding="utf-8")
    # self-check: every gold span must reproduce its stored text from the written file
    for t in tests:
        for s in t["snippets"]:
            body = (out / "corpus" / s["file_path"]).read_text(encoding="utf-8")
            assert body[s["span"][0] : s["span"][1]] == s["answer"], (subset, t["qid_source"])
    (out / "benchmarks" / f"{subset}.json").write_text(json.dumps({"tests": tests}, ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qasper", type=Path)
    ap.add_argument("--squad", type=Path)
    ap.add_argument("--squad-queries", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.qasper:
        docs, tests, stats = convert_qasper(args.qasper)
        write(args.out, "qasper", docs, tests)
        print("qasper", stats)
    if args.squad:
        docs, tests, stats = convert_squad(args.squad, args.squad_queries, args.seed)
        write(args.out, "squad", docs, tests)
        print("squad", stats)


if __name__ == "__main__":
    main()
