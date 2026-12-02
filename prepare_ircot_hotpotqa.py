"""Convert IRCoT's HotpotQA data into the input formats used by retrieve.py / bm25_retrieve.py.

  qa     : processed_data/hotpotqa/test_subsampled.jsonl  ->  {"question": [...], "answer": [[...], ...]}
  corpus : enwiki-20171001 abstracts dir (wiki_*.bz2)       ->  {"title": [...], "text": [...]}

Corpus passages are built the same way as IRCoT's retriever_server/build_index.py
(make_hotpotqa_documents): the abstract's sentences, stripped and joined with spaces.

Usage:
  python prepare_ircot_hotpotqa.py qa     <test_subsampled.jsonl> <out.json>
  python prepare_ircot_hotpotqa.py corpus <abstracts_dir>          <out.json>
  python prepare_ircot_hotpotqa.py beir_corpus <beir hotpotqa/corpus.jsonl> <out.json>
    (use this if nlp.stanford.edu is unreachable; BEIR mirrors the same abstracts:
     https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/hotpotqa.zip)
"""
import bz2
import glob
import json
import os
import sys

from tqdm import tqdm


def convert_qa(in_path, out_path):
    questions, answers = [], []
    with open(in_path) as f:
        for line in f:
            item = json.loads(line)
            questions.append(item["question_text"])
            spans = []
            for obj in item["answers_objects"]:
                spans.extend(obj["spans"])
            answers.append(spans)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"question": questions, "answer": answers}, f, ensure_ascii=False)
    print(f"Wrote {len(questions)} questions to {out_path}")


def convert_corpus(in_dir, out_path):
    files = sorted(glob.glob(os.path.join(in_dir, "*", "wiki_*.bz2")))
    if not files:
        sys.exit(f"No wiki_*.bz2 files found under {in_dir}")
    titles, texts = [], []
    for path in tqdm(files):
        with bz2.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                inst = json.loads(line)
                titles.append(inst["title"])
                texts.append(" ".join(s.strip() for s in inst["text"]))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"title": titles, "text": texts}, f, ensure_ascii=False)
    print(f"Wrote {len(titles)} passages to {out_path}")


def convert_beir_corpus(in_path, out_path):
    """Same 2017 abstracts, via BEIR's mirror (hotpotqa/corpus.jsonl)."""
    titles, texts = [], []
    with open(in_path, encoding="utf-8") as f:
        for line in tqdm(f):
            inst = json.loads(line)
            titles.append(inst["title"])
            texts.append(inst["text"])
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"title": titles, "text": texts}, f, ensure_ascii=False)
    print(f"Wrote {len(titles)} passages to {out_path}")


MODES = {"qa": convert_qa, "corpus": convert_corpus, "beir_corpus": convert_beir_corpus}

if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in MODES:
        sys.exit(__doc__)
    MODES[sys.argv[1]](sys.argv[2], sys.argv[3])
