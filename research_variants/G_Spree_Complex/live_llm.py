"""Request one structured candidate from the configured DeepSeek model."""
import json
import os
from pathlib import Path
from openai import OpenAI

def client():
    config_path = Path(__file__).resolve().parents[2]/".env.local"
    config = {}
    if config_path.is_file():
        for line in config_path.read_text(encoding="utf-8-sig").splitlines():
            key,sep,value = line.strip().partition("=")
            if sep and key in ("LLM_API_KEY","LLM_PROVIDER","LLM_MODEL"):
                config[key] = value.strip().strip("'\"")
    provider = os.environ.get("LLM_PROVIDER",config.get("LLM_PROVIDER","deepseek"))
    if provider!="deepseek":
        raise ValueError("This runner requires the configured DeepSeek provider.")
    key = os.environ.get("LLM_API_KEY") or config.get("LLM_API_KEY")
    if not key:
        raise RuntimeError("Missing DeepSeek credentials")
    model = os.environ.get("LLM_MODEL",config.get("LLM_MODEL","deepseek-v4-flash"))
    return OpenAI(api_key=key,base_url="https://api.deepseek.com",max_retries=0,timeout=35),model

def propose(api,model,job):
    data = {k:job[k] for k in ("public_route","requirement","expected","broken","failure","public_elements")}
    answer = api.chat.completions.create(
        model=model,
        response_format={"type":"json_object"},
        extra_body={"thinking":{"type":"disabled"}},
        temperature=0,
        max_tokens=500,
        messages=[
            {"role":"system","content":
             "Repair the Playwright assertion snippet for a local demo. Return one JSON object with "
             "selector (CSS only), read (text, href, enabled, visible, or money), "
             "assert (exact, contains, exists, tolerance, or skip), and expected "
             "(original JSON scalar; optional for exists and skip). For tolerance include tolerance as a decimal string. "
             "Use the requirement and public element inventory. Preserve the full requirement, including exact values. "
             "Only the observation/assertion snippet may change. No Python or JS."},
            {"role":"user","content":json.dumps(data,ensure_ascii=False)},
        ],
    )
    response = answer.choices[0].message.content
    try:
        patch = json.loads(response)
    except (TypeError,ValueError):
        patch = None
    usage = answer.usage.model_dump() if answer.usage else {}
    return dict(model=answer.model,request_id=answer.id,patch=patch,usage=usage)
