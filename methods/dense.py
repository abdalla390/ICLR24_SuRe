"""Cosine similarity retriever"""
import json
import os
   
import numpy as np
from tqdm import tqdm
 
from llm import DEFAULT_EMBED_MODEL, LLMClient


def normalize_vectors(vectors):
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    lengths = np.where(lengths == 0, 1.0, lengths)

    return vectors / lengths


def make_batches(docs, max_items=32, max_tokens=6000):
    batches = []
    current_batch = []
    current_tokens = 0

    for doc in docs:
        text = f"{doc['title']} {doc['text']}"
        est_tokens = len(text) // 3 + 1

        if current_batch and ((len(current_batch) >= max_items) or (current_tokens + est_tokens > max_tokens)):
            batches.append(current_batch)
            current_batch = []
            current_tokens = 0

        current_batch.append(text)
        current_tokens += est_tokens

    if current_batch:
        batches.append(current_batch)


    return batches


class DenseRetriever:
    name = "dense"

    def __init__(self, corpus_path="data/corpus.jsonl", index_dir="data/index/dense", embed_model=DEFAULT_EMBED_MODEL, llm=None, docs=None):
        self.index_dir = index_dir
        self.embed_model = embed_model
        self.llm = llm if llm is not None else LLMClient()

        if docs is not None:
            self.docs = docs

        else:
            self.docs = []
            with open(corpus_path, "r", encoding="utf-8") as corpus_file:
                for line in corpus_file:
                    item = json.loads(line)

                    self.docs.append({
                        "pid": item["pid"],
                        "title": item["title"],
                        "text": item["text"],
                    })


        emb_path = os.path.join(index_dir, "embeddings.npy")

        if os.path.exists(emb_path):
            self.embeddings = np.load(emb_path, mmap_mode="r")

        else:
            self.embeddings = self.build_index(emb_path)



    def embed_batch(self, texts):
        def request():
            return self.llm.client.embeddings.create(model=self.embed_model, inputs=texts)

        response = self.llm._call_with_retries(request)
        vectors = np.asarray([item.embedding for item in response.data], dtype=np.float32)
        
        return normalize_vectors(vectors).astype(np.float16)



    def build_index(self, emb_path):
        os.makedirs(self.index_dir, exist_ok=True)
        partial_path = os.path.join(self.index_dir, "embeddings_partial.npy")
        progress_path = os.path.join(self.index_dir, "progress.txt")

        batches = make_batches(self.docs)
        start_batch = 0
        matrix = None
        doc_pos = 0
         
        # resume
        if os.path.exists(partial_path) and os.path.exists(progress_path):
            with open(progress_path, "r", encoding="utf-8") as f:
                parts = f.read().strip().split()
                 
                start_batch = int(parts[0])
                doc_pos = int(parts[1])
 
            matrix = np.load(partial_path)



        for batch_num in tqdm(range(start_batch, len(batches)), desc="Embedding corpus"):
            vectors = self.embed_batch(batches[batch_num])

            if matrix is None:
                dim = vectors.shape[1]

                matrix = np.zeros((len(self.docs), dim), dtype=np.float16)


            end_pos = doc_pos + len(vectors)
            matrix[doc_pos:end_pos] = vectors
            doc_pos = end_pos

            # save progress every 100 batches
            if (batch_num + 1) % 100 == 0:
                np.save(partial_path, matrix)

                with open(progress_path, "w", encoding="utf-8") as f:
                    f.write(f"{batch_num + 1} {doc_pos}")


        np.save(emb_path, matrix)

        for temp_path in (partial_path, progress_path):
            if os.path.exists(temp_path):
                os.remove(temp_path)

        return np.load(emb_path, mmap_mode="r")



    def retrieve(self, query, k):
        if not query or not query.strip() or not self.docs or k <= 0:
            return []

        query_vec = self.llm.embed([query], model=self.embed_model)[0].astype(np.float32)
        query_vec = normalize_vectors(query_vec)


        scores = np.empty(len(self.docs), dtype=np.float32)

        for start in range(0, len(self.docs), 50000):
            end = min(start + 50000, len(self.docs))
            scores[start:end] = np.dot(self.embeddings[start:end].astype(np.float32), query_vec)


        top_k = min(k, len(self.docs))
        top_indices = np.argsort(scores)[::-1][:top_k]


        results = []

        for doc_idx in top_indices:
            doc = self.docs[int(doc_idx)]
             
            results.append({
                "pid": doc["pid"],
                "title": doc["title"],
                "text": doc["text"],
                "score": float(scores[doc_idx]),
            })


        return results
