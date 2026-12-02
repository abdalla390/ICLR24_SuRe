"""BM25 retrieval without Elasticsearch, using the `bm25s` library.

Inputs use the same formats as retrieve.py:
  --qa_data:         {"question": [...], "answer": [...]}
  --documents_pool:  {"title": [...], "text": [...]}

Output: a list of {"question", "answers", "contexts": [{"title", "text", "score"}]},
the format consumed by query_gpt.py / query_openllm.py.
"""
import argparse
import json
import os

import bm25s
from query_decompose import sub_questions
import Stemmer
STEMMER = Stemmer.Stemmer("english")

def main():
    parser = argparse.ArgumentParser(description="BM25 retrieval (no Elasticsearch).")
    parser.add_argument("--qa_data", required=True)
    parser.add_argument("--documents_pool", required=True)
    parser.add_argument("--num_retrieval", type=int, default=50)
    parser.add_argument("--output_folder", default="data/replica")
    parser.add_argument("--no_ans", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--num_questions", type=int, default=5)
    parser.add_argument("--query_decompose", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    print("=====> Loading QA Dataset")
    
    qa = json.load(open(args.qa_data))
    questions = qa["question"][:args.num_questions]

    if args.no_ans:
        answers = [None] * len(questions)
    else:
        answers = qa.get("answer", qa.get("answers"))

    print("=====> Loading Pool of Documents")
    pool = json.load(open(args.documents_pool))

    titles, texts = pool["title"], pool["text"]

    print(f"=====> Indexing {len(texts)} documents")
    corpus = [f"{t} {x}" for t, x in zip(titles, texts)]  # index title + text
    retriever = bm25s.BM25()
    retriever.index(bm25s.tokenize(corpus, stopwords="en", stemmer=STEMMER))
    #retriever.index(bm25s.tokenize(corpus, stopwords="en"))


    print(f"=====> Retrieving for {len(questions)} questions")
    k = min(args.num_retrieval, len(corpus))

    if args.query_decompose:
        # Interleave each original question with its sub-question:
        # [q0, sub0, q1, sub1, ...] so rows 2i and 2i+1 belong to question i.
        subs = sub_questions(questions)
        queries = [x for pair in zip(questions, subs) for x in pair]
    else:
        queries = questions

    doc_ids, scores = retriever.retrieve(
        bm25s.tokenize(queries, stopwords="en", stemmer=STEMMER), k=k
        #bm25s.tokenize(queries, stopwords="en"), k=k
    )

    res = []
    if args.query_decompose:
        for i, q in enumerate(questions):
            best = {}
            for j in (2 * i, 2 * i + 1):
                for d, s in zip(doc_ids[j], scores[j]):
                    s = float(s)
                    if d not in best or s > best[d]["score"]:
                        best[d] = {"title": titles[d], "text": texts[d], "score": s}

            ctxs = sorted(best.values(), key=lambda c: c["score"], reverse=True)
            ctxs = ctxs[:len(ctxs) // 2]

            res.append({"question": q, "answer": answers[i], "contexts": ctxs})
    else:

        for i, q in enumerate(questions):
            ctxs1 = [
                {"title": titles[d], "text": texts[d], "score": float(s)}
                for d, s in zip(doc_ids[i], scores[i])
            ]

            res.append({"question": q, "answer": answers[i], "contexts": ctxs1})

    os.makedirs(args.output_folder, exist_ok=True)
    out_path = os.path.join(args.output_folder, "hotpodqa_bm25.json")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(res, indent=4, ensure_ascii=False) + "\n")
    print(f"=====> Saved to {out_path}")


if __name__ == "__main__":
    main()
