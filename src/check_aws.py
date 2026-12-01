"""Diagnose AWS credential problems without printing any secret.

Run:  python -m src.check_aws
"""
import os
from pathlib import Path

from dotenv import dotenv_values

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
shell = dict(os.environ)                      # snapshot before .env is loaded
file_vals = dotenv_values(ENV_FILE) if ENV_FILE.exists() else {}

NAMES = ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
         "AWS_BEARER_TOKEN_BEDROCK", "AWS_PROFILE", "AWS_REGION", "AWS_DEFAULT_REGION"]

print(f".env file: {'found' if ENV_FILE.exists() else 'NOT found'} ({ENV_FILE})\n")
print(f"{'variable':28} {'in shell':9} {'in .env':8} notes")
for n in NAMES:
    s, f = shell.get(n), file_vals.get(n)
    notes = []
    if s and f and s != f:
        notes.append("CONFLICT: shell value overrides .env")
    for label, v in (("shell", s), ("env", f)):
        if v and (v != v.strip() or v[:1] in "\"'" or v[-1:] in "\"'"):
            notes.append(f"{label} value has spaces or quotes")
    print(f"{n:28} {'yes' if s else '-':9} {'yes' if f else '-':8} {'; '.join(notes)}")

from .config import AWS_REGION, BEDROCK_MODEL_ID  # noqa: E402  (loads .env)

key = os.getenv("AWS_ACCESS_KEY_ID", "")
print(f"\nEffective access key starts with: {key[:4] or '(none)'}  "
      f"(AKIA = long-lived, ASIA = temporary and needs AWS_SESSION_TOKEN)")
print(f"Session token set: {'yes' if os.getenv('AWS_SESSION_TOKEN') else 'no'}")
print(f"Region: {AWS_REGION}   Model: {BEDROCK_MODEL_ID}\n")

import boto3  # noqa: E402

try:
    ident = boto3.client("sts", region_name=AWS_REGION).get_caller_identity()
    print("STS identity check: OK ->", ident["Arn"])
except Exception as e:
    print("STS identity check: FAILED ->", type(e).__name__, str(e)[:200])
    if key.startswith("ASIA") and not os.getenv("AWS_SESSION_TOKEN"):
        print("Hint: temporary key (ASIA) but no AWS_SESSION_TOKEN.")
    print("Hint: temporary credentials expire. Get fresh ones and replace all three values together.")
    raise SystemExit(1)

try:
    r = boto3.client("bedrock-runtime", region_name=AWS_REGION).converse(
        modelId=BEDROCK_MODEL_ID,
        messages=[{"role": "user", "content": [{"text": "Reply with the word OK."}]}],
        inferenceConfig={"maxTokens": 10},
    )
    print("Bedrock model check: OK ->", r["output"]["message"]["content"][0]["text"].strip())
except Exception as e:
    print("Bedrock model check: FAILED ->", type(e).__name__, str(e)[:300])
    print("\nClaude inference profiles available in this region (set BEDROCK_MODEL_ID to one of these):")
    try:
        profiles = boto3.client("bedrock", region_name=AWS_REGION).list_inference_profiles(maxResults=1000)
        ids = sorted(p["inferenceProfileId"] for p in profiles["inferenceProfileSummaries"]
                     if "anthropic" in p["inferenceProfileId"])
        print("\n".join(f"  {i}" for i in ids) or "  (none found)")
    except Exception as e2:
        print("  could not list profiles:", type(e2).__name__, str(e2)[:200])
    raise SystemExit(1)
