import boto3
import json

# Create Bedrock runtime client
bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")

# ---------------------------------------
# Step 1 — Target Model (Amazon Nova Pro)
# ---------------------------------------

prompt = "Explain the benefits of cloud computing."

nova_body = {
    "messages": [
        {
            "role": "user",
            "content": [
                {"text": prompt}
            ]
        }
    ]
}

response = bedrock.invoke_model(
    modelId="amazon.nova-pro-v1:0",
    body=json.dumps(nova_body)
)

result = json.loads(response["body"].read())

model_answer = result["output"]["message"]["content"][0]["text"]

print("\n==============================")
print("NOVA PRO RESPONSE")
print("==============================\n")

print(model_answer)

# ---------------------------------------
# Step 2 — LLM as Judge (Claude Haiku)
# ---------------------------------------

judge_prompt = f"""
You are an AI evaluator.

Evaluate the following response based on:

1. Accuracy
2. Clarity
3. Completeness

Give a score from 1 to 10 and explain briefly.

Response:
{model_answer}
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

judge_output = judge_result["content"][0]["text"]

print("\n==============================")
print("JUDGE MODEL EVALUATION")
print("==============================\n")

print(judge_output)