import os
from mistralai.client import Mistral
from mistralai.client.models import SystemMessage, UserMessage

#result: Who was the foreign born victim of Singapore's caning punishment before Oliver Fricker experienced the same? [] What is the nationality of that person?

system_prompt = """
You break down complex, multi-step questions. When the user asks a question, identify the first piece of information that must be found before the full question can be answered. Respond with one simpler question that asks for that piece of information.

Rules:
- Output only the new question, with no explanation or answer.
- Ask exactly one question.
- The question must be simpler than the original and directly help solve it.

Example:
    user: In what year was the founder of the company that makes the iPhone born?
    assistant: Who is the founder of the company that makes the iPhone?

Example:
    user: What river flows through the capital city of the country that hosted the 2016 Summer Olympics?
    assistant: Which country hosted the 2016 Summer Olympics?
"""

API_KEY = os.environ.get("MISTRAL_API_KEY")
client = Mistral(api_key=API_KEY)

def easy_prompt(question, model="mistral-small-latest"):
    """
    Send a prompt to Mistral API and get a response

    Args:
        question (str): The question to ask, or prompt to send
        model (str): The model to use

    Returns:
        str: The model's response
    """
    messages = [
        SystemMessage(content=system_prompt),
        UserMessage(content=question),
    ]

    response = client.chat.complete(
        model=model,
        messages=messages
    )

    message = response.choices[0].message
    if not message or not message.content:
        raise RuntimeError(f"Mistral returnd no content for question {question!r}")

    contnet = message.content
    if isinstance(contnet, str):
        return contnet

    return "".join(getattr(chunk, "text", "") for chunk in contnet)


def sub_questions(questions) -> list:
    res = []
    for q in questions:
        res.append(easy_prompt(q))

    return res