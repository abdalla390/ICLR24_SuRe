import json
import argparse
import re
import string
from collections import Counter
import os
from prepare_data import join_sentences, make_pid

from llm import LLMClient

# Official normalization and token F1 from HotpotQA evaluation scripts (https://github.com/hotpotqa/hotpot) 
def normalize_answer(s):

    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(prediction, ground_truth):
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    ZERO_METRIC = (0, 0, 0)

    if normalized_prediction in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC
    if normalized_ground_truth in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return ZERO_METRIC
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1, precision, recall


def exact_match_score(prediction, ground_truth):
    return (normalize_answer(prediction) == normalize_answer(ground_truth))


def evaluate_method(method, method_name, shared_grader, fluff_marking, llm, k):
    total = len(shared_grader)

    if total == 0:
        return None


    exact_correct = 0
    f1_total = 0
    fluff_correct = 0

    recall_total = 0
    all_gold_correct = 0
    mrr_total = 0
    retrieval_count = 0

    
    for item in shared_grader:
        q_id = item["_id"]
        question = item["question"]

        if q_id in method['answer']:

            agent_answer = method["answer"][q_id]
            real_answer = item["answer"]
            

            if exact_match_score(agent_answer, real_answer):
                exact_correct +=1

            f1_total += f1_score(agent_answer, real_answer)[0]

            if fluff_marking:
                if llm_marking(llm, agent_answer, real_answer, question) == "Equal":
                    fluff_correct += 1

        
        if q_id in method['trace']:
            gold_pids = get_gold_pids(item)

            if gold_pids:
                retrieval_count += 1

                candidates = method['trace'][q_id]
                top_k = set(candidates[:k]) 

                recall_total += len(gold_pids & top_k) / len(gold_pids)

                if gold_pids.issubset(top_k):
                    all_gold_correct += 1

                for i in range(len(candidates)):
                    if candidates[i] in gold_pids:
                        rank = i + 1
                        mrr_total += 1.0 / rank

                        break


    
    print(f"For the method {method_name}")

    if method["answer"]:
        if fluff_marking:
            print(f"Fluff correct: {fluff_correct}, {(fluff_correct / total) * 100}%")

        print(f"Exactly correct: {exact_correct}, {(exact_correct / total) * 100}%")
        print(f'F1 total percentage: {(f1_total / total) * 100}%')

    if retrieval_count > 0:
        print(f"Recall top {k}: {(recall_total / retrieval_count) *100}%")
        print(f"AllGold top {k}: {all_gold_correct}, {(all_gold_correct / retrieval_count) * 100}%")
        print(f"MRR: {mrr_total / retrieval_count}")



def get_gold_pids(item):
    context_by_title = dict(item["context"])
    gold_pids = set()

    for (title, sent_idx) in item["supporting_facts"]:
        if title in context_by_title:
            text = join_sentences(context_by_title[title])

            if text:
                gold_pids.add(make_pid(title, text))

    return gold_pids



def load_method(path):
    if os.path.isdir(path):
        run_dir = path

        pred_path = os.path.join(run_dir, "predictions.json")
        trace_path = os.path.join(run_dir, "trace.jsonl")

    elif os.path.basename(path) == "predictions.json":
        run_dir = os.path.dirname(path)

        pred_path = path
        trace_path = os.path.join(run_dir, "trace.jsonl")

    else:
        pred_path = path
        trace_path = None


    answers = {}

    if os.path.exists(pred_path):
        with open(pred_path, "r", encoding="utf-8") as file:
            answers = json.load(file)['answer']

    trace = {}

    if trace_path and os.path.exists(trace_path):
        with open(trace_path, 'r', encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)

                if row.get("candidate_pids"):
                    trace[row["id"]] = row["candidate_pids"]

    return {"answer": answers, "trace": trace}


def llm_marking(llm, agent_answer, ground_truth_answer, question):
    if not agent_answer.strip():
        return "Not_Equal"
        
    if exact_match_score(agent_answer, ground_truth_answer):
        return "Equal"

    SYSTEM_PROMPT = """
    You are a HotpodQA grader that compares agents answers with ground truth answers.
    Given a question and two anwers answer with the following:
    
    If ground truth answers are the same as agents answers in meaning:
        answer with "Equal"
    otherwise:
        answer with "Not_Equal"
    
    You can only answer with "Equal" or "Not_Equal" nothing else
    """

    response = llm.chat([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"QA Question:{question}. Agent's Answer: {agent_answer}. Ground Truth Answer: {ground_truth_answer} "},
    ], model="mistral-large-latest", seed=42)

    return response.strip().strip('".')




def main():
    parser = argparse.ArgumentParser(description="Evaluates and compares two methods against exact and fluff marking")
    parser.add_argument("--method1_json", required=True)
    parser.add_argument("--method1_name", default="method1")
    parser.add_argument("--method2_json", required=True)
    parser.add_argument("--method2_name", default="method2")
    parser.add_argument("--grader_json", required=True)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--fluff_marking", action="store_true")
    args = parser.parse_args()

    with open(args.grader_json, "r", encoding="utf-8") as file:
        grader = json.load(file)

    method1 = load_method(args.method1_json)
    method2 = load_method(args.method2_json)


    shared_grader = []
    bridge_grader = []
    comparison_grader = []

    for item in grader:
        q_id = item["_id"]

        if (q_id in method1["answer"] or q_id in method1["trace"]) and (q_id in method2["answer"] or q_id in method2["trace"]):
            shared_grader.append(item)

            if item["type"] == "bridge":
                bridge_grader.append(item)

            elif item["type"] == "comparison":
                comparison_grader.append(item)



    if args.fluff_marking:
        llm = LLMClient()

    else:
        llm = None

    groups = [("Overall", shared_grader), ("Bridge", bridge_grader), ("Comparison", comparison_grader)]

    for (group_name, group_items) in groups:
        print(f"Group name {group_name}, number of questions: {len(group_items)}")

        evaluate_method(method1, args.method1_name, group_items, args.fluff_marking, llm, args.k)
        evaluate_method(method2, args.method2_name, group_items, args.fluff_marking, llm, args.k)


    if llm:
        llm.close()

    print(f"Number of questions assesed: {len(shared_grader)}")

if __name__ == "__main__":
    main()
