import os, json, sys, time, re, zipfile
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import ModelInference

ROOT = Path(r'C:\Users\Brandon Caylor\Desktop\hackathon')
OUT  = Path(r'C:\Users\Brandon Caylor\Desktop\hackathon\green'); APP=Path(r'C:\Users\Brandon Caylor\Desktop\hackathon\green\app'); LOGS=Path(r'C:\Users\Brandon Caylor\Desktop\hackathon\green\logs'); DATA=Path(r'C:\Users\Brandon Caylor\Desktop\hackathon\green\data')
ENVF = Path(r'C:\Users\Brandon Caylor\Desktop\hackathon\.env')
ZIPF = Path(r'C:\Users\Brandon Caylor\Desktop\hackathon\green\green_artifact.zip')

def out(msg): print(msg, flush=True)
def read_env():
    load_dotenv(dotenv_path=str(ENVF))
    env = {
        "api": os.getenv("WATSONX_API_KEY",""),
        "proj": os.getenv("WATSONX_PROJECT_ID",""),
        "url": os.getenv("WATSONX_URL",""),
        "model": os.getenv("WATSONX_MODEL",""),
        "temp": float(os.getenv("WATSONX_TEMPERATURE","0") or "0"),
        "max_tokens": int(os.getenv("WATSONX_MAX_NEW_TOKENS","64") or "64"),
    }
    miss = [k for k,v in env.items() if k in ("api","proj") and not v]
    if miss:
        raise RuntimeError(f"Missing required env: {miss}. Edit {ENVF}.")
    return env

def make_client(env, model_id=None):
    creds = Credentials(url=env["url"], api_key=env["api"])
    return ModelInference(
        model_id=model_id or env["model"],
        credentials=creds,
        project_id=env["proj"],
        params={"temperature":env["temp"], "max_new_tokens":env["max_tokens"]}
    )

def wx_call(mi, prompt):
    t0 = time.time()
    r  = mi.generate_text(prompt=prompt)
    dt = int((time.time()-t0)*1000)
    if isinstance(r, dict) and r.get("results"):
        txt = r["results"][0].get("generated_text","")
    else:
        txt = str(r)
    return {"latency_ms":dt, "text":txt}

def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

def simple_tokens(s):  # crude char/4 heuristic
    return max(1, len(s)//4)

def main():
    # 1) Preflight (same logic you verified)
    env = read_env()
    try:
        mi_probe = make_client(env)
        probe = wx_call(mi_probe, "ping")
        out(f"[1/4] Preflight OK  model={env['model']} project={env['proj']} latency={probe['latency_ms']}ms")
    except Exception as e:
        print(json.dumps({"ok":False,"phase":"preflight","error":str(e)[:500]}))
        sys.exit(1)

    # 2) Baseline
    mi = make_client(env)
    baseline_prompt = "You are a helpful assistant. Answer briefly. Q: What is one energy-saving tip for ML workloads?"
    b = wx_call(mi, baseline_prompt)
    b_rec = {"engine":"watsonx","model":env["model"],"phase":"baseline","latency_ms":b["latency_ms"],
             "len":len(b["text"]), "tokens_est": simple_tokens(b["text"]), "text": b["text"]}
    write_jsonl(LOGS/"baseline_run.jsonl", [b_rec])
    out("[2/4] Baseline  logs/baseline_run.jsonl")

    # 3) GREEN (gated prompt)
    green_prompt = ("You are GREEN, an energy-cost-aware assistant. "
                    "When answering, prefer concise guidance that reduces compute and rework. "
                    "Q: What is one energy-saving tip for ML workloads?")
    g = wx_call(mi, green_prompt)
    g_rec = {"engine":"watsonx","model":env["model"],"phase":"green","latency_ms":g["latency_ms"],
             "len":len(g["text"]), "tokens_est": simple_tokens(g["text"]), "text": g["text"]}
    write_jsonl(LOGS/"green_run.jsonl", [g_rec])
    out("[3/4] GREEN  logs/green_run.jsonl")

    # 4) Analyze
    calls = 2
    tokens = b_rec["tokens_est"] + g_rec["tokens_est"]
    report = {
        "summary":{
            "calls": calls,
            "tokens_est": tokens,
            "models": [env["model"]],
            "latency_ms_total": b_rec["latency_ms"] + g_rec["latency_ms"]
        },
        "runs":{
            "baseline": b_rec,
            "green": g_rec
        }
    }
    (OUT/"report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    out("[4/4] Analyze  report.json")

    # 5) Package
    with zipfile.ZipFile(ZIPF, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(OUT/"report.json", arcname="report.json")
        z.write(LOGS/"baseline_run.jsonl", arcname="logs/baseline_run.jsonl")
        z.write(LOGS/"green_run.jsonl", arcname="logs/green_run.jsonl")
        z.writestr("README.txt", "GREEN artifact (baseline + gated)  minimal proof bundle.\n")
    out(f"Packaged: {ZIPF}")

if __name__ == "__main__":
    main()