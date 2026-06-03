import boto3
import json
from datasets import load_dataset

print("\nLoading GSM8K dataset...\n")

# Initialize Bedrock client
bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")

dataset = load_dataset("gsm8k", "main")

# Take only 2 questions for demo
questions = dataset["test"].select(range(2))

for i, item in enumerate(questions):

    question = item["question"]
    correct_answer = item["answer"]

    print("\n===================================")
    print(f"QUESTION {i+1}")
    print("===================================\n")

    print("Question:")
    print(question)

    # -----------------------------
    # Ask Nova Pro
    # -----------------------------

    prompt = f"""
Solve the following reasoning problem step by step.

Question:
{question}
"""

    body = {
        "messages": [
            {
                "role": "user",
                "content": [{"text": prompt}]
            }
        ]
    }

    response = bedrock.invoke_model(
        modelId="amazon.nova-pro-v1:0",
        body=json.dumps(body)
    )

    result = json.loads(response["body"].read())
    model_answer = result["output"]["message"]["content"][0]["text"]

    print("\nModel Answer:\n")
    print(model_answer)

    # -----------------------------
    # Judge Model
    # -----------------------------

    judge_prompt = f"""
You are evaluating a benchmark reasoning answer.

Question:
{question}

Model Answer:
{model_answer}

Correct Answer:
{correct_answer}

Evaluate:
1. Is reasoning correct?
2. Is final answer correct?

Return:
Score (1-10)
Correct/Incorrect
Explanation
"""

    judge_body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 200,
        "messages": [
            {
                "role": "user",
                "content": judge_prompt
            }
        ]
    }

    judge_response = bedrock.invoke_model(
        modelId="anthropic.claude-3-haiku-20240307-v1:0",
        body=json.dumps(judge_body)
    )

    judge_result = json.loads(judge_response["body"].read())

    print("\nJudge Evaluation:\n")
    print(judge_result["content"][0]["text"])


print("\nBenchmark demo completed.\n")