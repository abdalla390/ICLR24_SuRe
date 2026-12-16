"""Retriever combining BM25 and cosine similarity with RRF"""

from llm import DEFAULT_EMBED_MODEL

from methods.dense import DenseRetriever
from retrievers import BM25Retriever, rrf_fuse


class HybridRetriever:
    name = "hybrid"

    def __init__(self, corpus_path="data/corpus.jsonl", bm25_index_dir="data/index/bm25", dense_index_dir="data/index/dense", embed_model=DEFAULT_EMBED_MODEL, llm=None): 
        self.bm25 = BM25Retriever(corpus_path, bm25_index_dir)
        self.dense = DenseRetriever(corpus_path, dense_index_dir, embed_model, llm, self.bm25.docs)


    def retrieve(self, query, k):
        if not query or not query.strip() or k <= 0: 
            return []


        pool_k = max(100, k)

        bm25_hits = self.bm25.retrieve(query, pool_k)
        dense_hits = self.dense.retrieve(query, pool_k)
  
        return rrf_fuse([bm25_hits, dense_hits], k=k, rrf_k=60)
