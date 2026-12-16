from retrievers import rrf_fuse

BRIDGE_PROMPT = """You help answer multi-hop questions by finding missing evidence. You are given a question and the passages retrieved so far.

If the passages already contain everything needed to answer the question, reply with exactly:
DONE

Otherwise, identify the bridge entity (the person, place, work or thing found in the passages that links to the missing information) and write one short search query for the missing evidence. Reply in exactly this format:
Bridge: <entity>
Query: <search query>

Example:
    question: In what year was the founder of the company that makes the iPhone born?
    passages: The iPhone is a line of smartphones made by Apple Inc. ...
    reply:
    Bridge: Apple Inc.
    Query: Apple Inc. founder Steve Jobs born
"""


def find_bridge(question, passages, llm):
    text = ""
    for i, doc in enumerate(passages, start=1):
        text += f"Passage #{i} Title: {doc['title']}\nPassage #{i} Text: {doc['text']}\n\n"
    text += f"Question: {question}"

    reply = llm.chat([
        {"role": "system", "content": BRIDGE_PROMPT},
        {"role": "user", "content": text},
    ])

    bridge, query = "", ""
    for line in reply.splitlines():
        line = line.strip()
        if line.lower().startswith("bridge:"):
            bridge = line[len("bridge:"):].strip()
        elif line.lower().startswith("query:"):
            query = line[len("query:"):].strip()

    return bridge, query


def gather_contexts(question, retriever, llm, k, depth=50, max_hops=2):
    depth = max(k, depth)
    hit_lists = [retriever.retrieve(question, depth)]
    fused = hit_lists[0]
    queries = [question]
    bridges = []
    stop = "max_hops"

    for _ in range(max_hops):
        bridge, query = find_bridge(question, fused[:k], llm)

        if not query:
            stop = "llm_done"
            break
        if query.lower() in (q.lower() for q in queries):
            stop = "repeated_query"
            break

        queries.append(query)
        bridges.append(bridge)
        hit_lists.append(retriever.retrieve(query, depth))

        # RRF merges the hop lists and removes duplicate pids
        top_pids = [doc["pid"] for doc in fused[:k]]
        fused = rrf_fuse(hit_lists, depth)

        if [doc["pid"] for doc in fused[:k]] == top_pids:
            stop = "no_new_passages"
            break

    return fused, {"queries": queries, "bridges": bridges, "stop": stop}
