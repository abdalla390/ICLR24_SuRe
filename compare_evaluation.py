import json
import argparse
import re
import string
from collections import Counter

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


def evaluate_method(method, method_name, shared_grader, fluff_marking, llm):
    total = len(shared_grader)

    if total == 0:
        return None


    exact_correct = 0
    f1_total = 0
    fluff_correct = 0

    
    for item in shared_grader:
        q_id = item["_id"]
        question = item["question"]

        agent_answer = method["answer"][q_id]
        real_answer = item["answer"]
        

        if exact_match_score(agent_answer, real_answer):
            exact_correct +=1

        f1_total += f1_score(agent_answer, real_answer)[0]

        if fluff_marking:
            if llm_marking(llm, agent_answer, real_answer, question) == "Equal":
                fluff_correct += 1

    
    print(f"For the method {method_name}")

    if fluff_marking:
        print(f"Fluff correct: {fluff_correct}, {(fluff_correct / total) * 100}%")


    print(f"Exactly correct: {exact_correct}, {(exact_correct / total) * 100}%")
    print(f'F1 total percentage: {(f1_total / total) * 100}%')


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
    parser.add_argument("--fluff_marking", action="store_true")
    args = parser.parse_args()

    with open(args.grader_json, "r", encoding="utf-8") as file:
        grader = json.load(file)

    with open(args.method1_json, "r", encoding="utf-8") as file:
        method1 = json.load(file)

    with open(args.method2_json, "r", encoding="utf-8") as file:
        method2 = json.load(file)


    shared_grader = []
    bridge_grader = []
    comparison_grader = []

    for item in grader:
        q_id = item["_id"]

        if q_id in method1["answer"] and q_id in method2["answer"]:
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

        evaluate_method(method1, args.method1_name, group_items, args.fluff_marking, llm)
        evaluate_method(method2, args.method2_name, group_items, args.fluff_marking, llm)


    if llm:
        llm.close()

    print(f"Number of questions assesed: {len(shared_grader)}")

if __name__ == "__main__":
    main()
