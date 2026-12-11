import json
import argparse

from llm import LLMClient

def llm_marking(agent_answer, ground_truth_answer, question):
    llm = LLMClient()

    SYSTEM_PROMPT = """
    You are a HotpodQA grader that compares agents answers with ground truth answers.
    Given a question and two anwers answer with the following:
    
    If ground truth answers are the same as agents answers in meaning:
        answer with "Equal"
    otherwise:
        answer with "Not_Equal"
    
    You can only answer with "Equal" or "Not_Equal" nothing else
    """

    return llm.chat([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"QA Question:{question}. Agent's Answer: {agent_answer}. Ground Truth Answer: {ground_truth_answer} "},
    ], model="mistral-large-latest", seed=42)




def main():
    parser = argparse.ArgumentParser(description="Evaluates and compares two methods against exact and fluff marking")
    parser.add_argument("--method1_json", required=True)
    parser.add_argument("--method1_name", default="method1")
    parser.add_argument("--method2_json", required=True)
    parser.add_argument("--method2_name", default="method2")
    parser.add_argument("--grader_json", required="True")
    parser.add_argument("--fluff_marking", action="store_true")
    args = parser.parse_args()

    with open(args.grader_json, "r") as file:
        grader = json.load(file)

    with open(args.method1_json,"r") as file:
        method1 = json.load(file)

    with open(args.method2_json, "r") as file:
        method2 = json.load(file)

    method1_ans = []
    for ans in method1["answer"]:
        method1_ans.append(method1["answer"][ans])

    method2_ans = []
    for ans in method2["answer"]:
        method2_ans.append(method2["answer"][ans])

    real_answers = []
    for i in range(len(method1_ans)):
        real_answers.append(grader[i]["answer"])


    exact_corrcet_method1 = 0
    exact_corrcet_method2 = 0
    for i in range(len(method1_ans)):
        if method1_ans[i] == real_answers[i]:
            exact_corrcet_method1 += 1
        if method2_ans[i] == real_answers[i]:
            exact_corrcet_method2 += 1

    if args.fluff_marking:
        questions = []
        for i in range(len(method1_ans)):
            questions.append(grader[i]["question"])


        fluff_corrcet_method1 = 0
        fluff_corrcet_method2 = 0
        for i in range(len(method1_ans)):
            if llm_marking(method1_ans[i], real_answers[i], questions[i]) == "Equal":
                fluff_corrcet_method1 += 1
            if llm_marking(method2_ans[i], real_answers[i], questions[i]) == "Equal":
                fluff_corrcet_method2 += 1
        print(f"The fluff correct answers for file {args.method1_name}: {fluff_corrcet_method1}. Percentage: {(fluff_corrcet_method1/len(method1_ans))* 100}%")
        print(f"The fluff correct answers for file {args.method2_name}: {fluff_corrcet_method2}. Percentage: {(fluff_corrcet_method2/len(method2_ans))* 100}%")


    
    print(f"The exact correct answers for file {args.method1_name}: {exact_corrcet_method1}. Percentage: {(exact_corrcet_method1/len(method1_ans))* 100}%")
    print(f"The exact correct answers for file {args.method2_name}: {exact_corrcet_method2}. Percentage: {(exact_corrcet_method2/len(method2_ans))* 100}%")
    print(f"Number of questions assesed: {len(method1_ans)}")
if __name__ == "__main__":
    main()

