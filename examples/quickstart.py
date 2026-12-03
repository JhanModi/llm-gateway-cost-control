"""Quickstart: call the gateway with the official OpenAI Python SDK.

    uv run python examples/quickstart.py "Say hello in five words."

GATEWAY_URL defaults to http://127.0.0.1:8000/v1.
"""

import os
import sys

from openai import OpenAI

client = OpenAI(
    base_url=os.environ.get("GATEWAY_URL", "http://127.0.0.1:8000/v1"),
    api_key="unused",  # the gateway holds the real provider keys
)

prompt = sys.argv[1] if len(sys.argv) > 1 else "Say hello in five words."

resp = client.chat.completions.create(
    model="gpt-oss-120b",  # ignored for now: each provider uses its configured model
    messages=[{"role": "user", "content": prompt}],
    max_completion_tokens=200,
)

print(resp.choices[0].message.content)
print(f"model={resp.model} usage={resp.usage}")
