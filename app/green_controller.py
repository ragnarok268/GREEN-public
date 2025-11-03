"""
G.R.E.E.N. controller: baseline vs green (auto gating + optional HITL).
Logs per-call overhead and rough token estimates for energy accounting.
"""
import os, time, json, argparse, re, random
from pathlib import Path

try:
    from dotenv import load_dotenv, find_dotenv
    load_dotenv(find_dotenv())
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"; DATA.mkdir(exist_ok=True)
LOGS = ROOT / "logs"; LOGS.mkdir(exist_ok=True)

PROMPTS = []
pfile = DATA / "prompts.jsonl"
if pfile.exists():
    with pfile.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line=line.strip()
            if not line: continue
            try:
                obj = json.loads(line)
                PROMPTS.append((i, obj["prompt"]))
            except Exception:
                pass
else:
    # minimal defaults (idempotent behavior)
    PROMPTS = [
        (1,"List three ways to reduce AI inference energy without retraining."),
        (2,"Explain why skipping redundant reasoning saves compute."),
        (3,"Give 4 bullets on sustainable AI practices for data centers."),
        (4,"When is a second pass valuable? One-line rule."),
        (5,"Short: what is HITL and why use it?")
    ]

WH_PER_TOKEN = 0.003
PER_CALL_WH  = 0.05

USE_WATSONX = os.getenv("USE_WATSONX","0") == "1"

def _wx():
    try:
        from ibm_watsonx_ai import Credentials
        from ibm_watsonx_ai.foundation_models import ModelInference
        creds = Credentials(url=os.getenv("WATSONX_URL","https://us-south.ml.cloud.ibm.com"), api_key=os.getenv("WATSONX_API_KEY",""))
        mi = ModelInference(
            model_id=os.getenv("WATSONX_MODEL","ibm/granite-3-2-8b-instruct"),
            credentials=creds,
            project_id=os.getenv("WATSONX_PROJECT_ID", None),
            params={
                "max_new_tokens": int(os.getenv("WATSONX_MAX_NEW_TOKENS","256")),
                "temperature": float(os.getenv("WATSONX_TEMPERATURE","0"))
            }
        )
        return mi
    except Exception:
        return None

def call_model(prompt: str) -> dict:
    if USE_WATSONX:
        mi = _wx()
        if mi is not None:
            t0 = time.time()
            try:
                txt = mi.generate_text(prompt=prompt)
                if isinstance(txt, dict) and "results" in txt:
                    out = txt["results"][0].get("generated_text","")
                else:
                    out = str(txt)
                latency = time.time()-t0
                tokens = max(1, len(re.findall(r"\S+", out)))
                return {"engine":"watsonx","text":out,"tokens":tokens,"latency_s":latency}
            except Exception:
                pass
    # fallback dummy
    random.seed(hash(prompt) % (2**32))
    tokens = random.randint(90,150)
    time.sleep(0.05)
    text = (" ".join(["Result"]*min(5, tokens//10))) + f": {prompt[:60]}"
    return {"engine":"dummy","text":text,"tokens":tokens,"latency_s":0.05}

STOP_PHRASES = ("In summary","Therefore","Conclusion","Overall","Key points")
END_OK = (".","?","!",":")
def repetition_ratio(text: str) -> float:
    toks = re.findall(r"\w+", text.lower())
    return (len(set(toks))/max(1,len(toks)))
def ends_clean(text: str) -> bool:
    t = text.strip()
    return len(t)>0 and t[-1] in END_OK
def contains_stop_phrase(text: str) -> bool:
    t = text.lower()
    return any(p in t for p in (s.lower() for s in STOP_PHRASES))
def ngram_diversity(text: str, n=2) -> float:
    toks = re.findall(r"\w+", text.lower())
    grams = list(zip(*[toks[i:] for i in range(n)]))
    return (len(set(grams))/max(1,len(grams)))

def green_decide(text: str, tokens: int) -> str:
    score = 0
    if tokens >= 60: score += 1
    if ends_clean(text): score += 1
    if repetition_ratio(text) >= 0.60: score += 1
    if contains_stop_phrase(text) or ngram_diversity(text) >= 0.55: score += 1
    return "stop" if score >= 3 else "refine"

def refine_prompt(prev_text: str, original: str) -> str:
    return f"Refine briefly; no repetition.\nOriginal: {original}\nDraft:\n{prev_text}\nRefined:"

def run(mode: str, hitl: str):
    out = LOGS / f"{mode}_run.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for pid, prompt in PROMPTS:
            draft = call_model(prompt)
            decision = "always_refine"
            passes = 1
            final = draft
            if mode == "green":
                decision = green_decide(draft["text"], draft["tokens"])
                if hitl == "approve":
                    # Non-blocking HITL: auto-accept if clean & long enough
                    if draft["tokens"] >= 80 and ends_clean(draft["text"]):
                        decision = "stop"
            if mode == "baseline" or (mode=="green" and decision=="refine"):
                passes = 2
                final = call_model(refine_prompt(draft["text"], prompt))

            tokens_total = draft["tokens"] + (0 if (mode=="green" and decision=="stop") else final["tokens"])
            wh_total = round(tokens_total * WH_PER_TOKEN + passes * PER_CALL_WH, 6)

            entry = {
                "prompt_id": pid,
                "mode": mode,
                "passes_made": passes,
                "output_tokens": final["tokens"],
                "tokens_total": tokens_total,
                "decision": decision if mode=="green" else "always_refine",
                "latency_ms": int(1000*(draft.get("latency_s",0)+final.get("latency_s",0))),
                "wh": wh_total,
                "engine": final.get("engine","unknown"),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            f.write(json.dumps(entry)+"\n")
    print(f"{mode.upper()} \u2192 {out.name}")