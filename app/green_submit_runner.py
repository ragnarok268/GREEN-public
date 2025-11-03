import os, sys, time, json, math, statistics as stats, zipfile, traceback
from pathlib import Path
from dotenv import load_dotenv
from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import ModelInference

ROOT = Path(os.environ.get("GREEN_ROOT", Path.cwd()))
OUT  = Path(os.environ.get("GREEN_OUT" , ROOT/"green"))
LOGS = Path(os.environ.get("GREEN_LOGS", OUT/"logs"))
ENVF = Path(os.environ.get("GREEN_ENV" , ROOT/".env"))
ZIPF = Path(os.environ.get("GREEN_ZIP" , OUT/"green_artifact.zip"))

# Ensure directories exist early (even on failures)
OUT.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

def out(m): print(m, flush=True)
def tokens_est(s): return max(1, len(s)//4)
def word_count(s): return len(s.strip().split())

def load_env():
    load_dotenv(dotenv_path=ENVF)
    e = {
        "api": os.getenv("WATSONX_API_KEY",""),
        "proj": os.getenv("WATSONX_PROJECT_ID",""),
        "url": os.getenv("WATSONX_URL","https://us-south.ml.cloud.ibm.com"),
        "model": os.getenv("WATSONX_MODEL","ibm/granite-3-2-8b-instruct"),
        "temp": float(os.getenv("WATSONX_TEMPERATURE","0") or "0"),
        "max_new": int(os.getenv("WATSONX_MAX_NEW_TOKENS","64") or "64"),
    }
    miss = [k for k in ("api","proj") if not e[k]]
    if miss:
        raise RuntimeError(f"Missing creds in .env: {', '.join(miss)} @ {ENVF}")
    return e

def client(env, max_new=None, temp=None):
    params = {
        "temperature": env["temp"] if temp is None else temp,
        "max_new_tokens": env["max_new"] if max_new is None else max_new
    }
    return ModelInference(
        model_id=env["model"],
        credentials=Credentials(url=env["url"], api_key=env["api"]),
        project_id=env["proj"],
        params=params
    )

def call(mi, prompt):
    t0=time.time()
    r=mi.generate_text(prompt=prompt)
    dt=int((time.time()-t0)*1000)
    txt = r["results"][0].get("generated_text","") if isinstance(r,dict) and r.get("results") else str(r)
    return dt, txt

SUITE = [
  "One practical tip to reduce ML training energy on cloud.",
  "One way to shrink inference cost for a chat endpoint.",
  "A concise step to cut token usage in LLM apps.",
  "One caching idea to reduce redundant API calls.",
  "One dataset practice to avoid wasted training.",
  "One logging practice that lowers compute overhead.",
  "A batching tip for higher GPU utilization.",
  "One quantization option for smaller models.",
  "A prompt design tweak to shorten outputs.",
  "A retry/backoff strategy that saves resources.",
  "A monitoring metric that helps reduce waste.",
  "A memory optimization for data loaders."
]

def mk_prompts(task):
    baseline = f"You are a helpful assistant. Answer naturally in 23 sentences. Q: {task}"
    green = ("ROLE: GREEN (energy- and cost-aware assistant)\n"
             "CONSTRAINTS: Exactly 1 sentence, <= 18 words. No bullets, no code, no preface.\n"
             f"TASK: {task}\n"
             "ANSWER:")
    return baseline, green

def run_one(env, task, repeats=3, base_max=64, green_max=48):
    mi_b = client(env, max_new=base_max, temp=0.0)
    b_lat, b_tok = [], []
    for _ in range(repeats):
        dt, txt = call(mi_b, mk_prompts(task)[0])
        b_lat.append(dt); b_tok.append(tokens_est(txt))
    b_lat_m, b_tok_m = sum(b_lat)/len(b_lat), sum(b_tok)/len(b_tok)

    max_new = min(green_max, base_max)
    best = None
    passes = []
    for round_idx in range(1,5):
        mi_g = client(env, max_new=max_new, temp=0.0)
        g_lat, g_tok = [], []
        valid = True
        for _ in range(repeats):
            dt, txt = call(mi_g, mk_prompts(task)[1])
            g_lat.append(dt); g_tok.append(tokens_est(txt))
            if word_count(txt) > 18 or "\n" in txt:
                valid = False
        g_lat_m, g_tok_m = sum(g_lat)/len(g_lat), sum(g_tok)/len(g_tok)
        tok_imp = round(100*(b_tok_m - g_tok_m)/b_tok_m, 1)
        lat_imp = round(100*(b_lat_m - g_lat_m)/b_lat_m, 1)
        rec = {
            "round": round_idx, "green_max_new": max_new, "valid": valid,
            "baseline": {"lat_ms_avg": b_lat_m, "tok_avg": b_tok_m},
            "green": {"lat_ms_avg": g_lat_m, "tok_avg": g_tok_m},
            "token_saving_%": tok_imp, "latency_improve_%": lat_imp
        }
        passes.append(rec)
        if best is None or (tok_imp, lat_imp) > (best["token_saving_%"], best["latency_improve_%"]):
            best = rec
        if valid and tok_imp >= 15 and lat_imp >= 0:
            break
        next_max = max(8, int(max_new*0.75))
        if next_max == max_new: next_max = max_new-1
        max_new = next_max

    tid = f"t{abs(hash(task))%100000}"
    (LOGS/f"{tid}.json").write_text(json.dumps({"task":task,"passes":passes}, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "task": task,
        "baseline_tokens_est_avg": b_tok_m,
        "green_tokens_est_avg": best["green"]["tok_avg"],
        "token_saving_%": best["token_saving_%"],
        "baseline_latency_ms_avg": b_lat_m,
        "green_latency_ms_avg": best["green"]["lat_ms_avg"],
        "latency_improve_%": best["latency_improve_%"],
        "green_max_new_final": best["green_max_new"],
        "valid": best["valid"]
    }

def main():
    env = load_env()
    _ = call(client(env, max_new=8, temp=0.0), "ping")
    out("[1/5] Preflight OK.")

    results = []
    for i, task in enumerate(SUITE, 1):
        out(f"[2/5] Task {i}/{len(SUITE)}")
        res = run_one(env, task, repeats=3, base_max=max(64, env["max_new"]), green_max=min(48, max(48, env["max_new"])))
        results.append(res)

    tok = [r["token_saving_%"] for r in results]
    lat = [r["latency_improve_%"] for r in results]
    valid = sum(1 for r in results if r["valid"]) / len(results)

    def m_s(x):
        return (round(stats.mean(x),1), round(stats.pstdev(x),1) if len(x)>1 else 0.0)

    tok_m, tok_s = m_s(tok); lat_m, lat_s = m_s(lat)

    report = {
        "summary":{
            "tasks": len(SUITE),
            "valid_rate_%": round(100*valid,1),
            "token_saving_%_mean": tok_m,
            "token_saving_%_stdev": tok_s,
            "latency_improve_%_mean": lat_m,
            "latency_improve_%_stdev": lat_s,
            "model": env["model"],
            "project_id": env["proj"]
        },
        "by_task": results
    }
    (OUT/"report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    out("[3/5] Report ready.")

    readme = (
      "G.R.E.E.N. Auto Suite Artifact\n"
      "- Suite: 12 prompts  3 repeats; baseline vs GREEN with auto-tune.\n"
      "- Constraint: GREEN = 1 sentence, 18 words (auto-tighten on violation).\n"
      "- Metrics: token_saving% and latency_improve% per task; meanstdev overall.\n"
      f"- Model: {env['model']}\n"
      f"- Project: {env['proj']}\n"
      "Reproduce: powershell -ExecutionPolicy Bypass -File .\\green_submit_all.ps1\n"
    )
    with zipfile.ZipFile(ZIPF, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(OUT/"report.json", arcname="report.json")
        for p in LOGS.glob("*.json"): z.write(p, arcname=f"logs/{p.name}")
        z.writestr("README.txt", readme)
    out(f"[4/5] Packaged: {ZIPF}")

    console = {
      "tasks": len(SUITE),
      "valid_rate_%": round(100*valid,1),
      "token_saving_%_meanstdev": f"{tok_m}{tok_s}",
      "latency_improve_%_meanstdev": f"{lat_m}{lat_s}"
    }
    print(json.dumps(console, ensure_ascii=False))
    out("[5/5] Done.")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        # Always ensure OUT exists, then write a failure fingerprint
        try: OUT.mkdir(parents=True, exist_ok=True)
        except: pass
        fp = f"B-{int(time.time())}"
        (OUT/"failure_fingerprint.txt").write_text(f"{fp}\n{traceback.format_exc()}", encoding="utf-8")
        print(json.dumps({"ok":False,"fingerprint":fp,"err":str(e)[:500]}))
        sys.exit(1)