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

    method1_ans = []
    method2_ans = []
    real_answers = []
    questions = []

    for item in grader:
        q_id = item["_id"]

        if q_id in method1["answer"] and q_id in method2["answer"]:
            method1_ans.append(method1["answer"][q_id])
            method2_ans.append(method2["answer"][q_id])
            
            real_answers.append(item["answer"])
            questions.append(item["question"])


    exact_corrcet_method1 = 0
    exact_corrcet_method2 = 0
    f1_method1 = 0.0
    f1_method2 = 0.0

    for i in range(len(method1_ans)):
        if exact_match_score(method1_ans[i], real_answers[i]):
            exact_corrcet_method1 += 1
        if exact_match_score(method2_ans[i], real_answers[i]):
            exact_corrcet_method2 += 1
            
        f1_method1 += f1_score(method1_ans[i], real_answers[i])[0]
        f1_method2 += f1_score(method2_ans[i], real_answers[i])[0]

    if args.fluff_marking:
        llm = LLMClient()

        fluff_corrcet_method1 = 0
        fluff_corrcet_method2 = 0

        for i in range(len(method1_ans)):
            if llm_marking(llm, method1_ans[i], real_answers[i], questions[i]) == "Equal":
                fluff_corrcet_method1 += 1
                
            if llm_marking(llm, method2_ans[i], real_answers[i], questions[i]) == "Equal":
                fluff_corrcet_method2 += 1

        llm.close()
        print(f"The fluff correct answers for file {args.method1_name}: {fluff_corrcet_method1}. Percentage: {(fluff_corrcet_method1/len(method1_ans))* 100}%")
        print(f"The fluff correct answers for file {args.method2_name}: {fluff_corrcet_method2}. Percentage: {(fluff_corrcet_method2/len(method2_ans))* 100}%")


    
    print(f"The exact correct answers for file {args.method1_name}: {exact_corrcet_method1}. Percentage: {(exact_corrcet_method1/len(method1_ans))* 100}%")
    print(f"The exact correct answers for file {args.method2_name}: {exact_corrcet_method2}. Percentage: {(exact_corrcet_method2/len(method2_ans))* 100}%")
    print(f"The F1 score for file {args.method1_name}: {(f1_method1/len(method1_ans))* 100}%")
    print(f"The F1 score for file {args.method2_name}: {(f1_method2/len(method2_ans))* 100}%")
    print(f"Number of questions assesed: {len(method1_ans)}")

if __name__ == "__main__":
    main()
