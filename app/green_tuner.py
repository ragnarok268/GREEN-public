import os, sys, time, json, zipfile, traceback
from pathlib import Path
from dotenv import load_dotenv
from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import ModelInference

ROOT=Path(r'C:\Users\Brandon Caylor\Desktop\hackathon'); OUT=Path(r'C:\Users\Brandon Caylor\Desktop\hackathon\green'); LOGS=Path(r'C:\Users\Brandon Caylor\Desktop\hackathon\green\logs'); ZIPF=Path(r'C:\Users\Brandon Caylor\Desktop\hackathon\green\green_artifact.zip'); ENVF=Path(r'C:\Users\Brandon Caylor\Desktop\hackathon\.env')

def out(m): print(m, flush=True)
def tokens_est(s): return max(1, len(s)//4)

def load_env():
    load_dotenv(dotenv_path=ENVF)
    e = {
        "api": os.getenv("WATSONX_API_KEY",""),
        "proj": os.getenv("WATSONX_PROJECT_ID",""),
        "url": os.getenv("WATSONX_URL","https://us-south.ml.cloud.ibm.com"),
        "model": os.getenv("WATSONX_MODEL","ibm/granite-3-2-8b-instruct"),
        "temp": float(os.getenv("WATSONX_TEMPERATURE","0") or "0"),
        "max_new_tokens": int(os.getenv("WATSONX_MAX_NEW_TOKENS","64") or "64"),
    }
    if not e["api"] or not e["proj"]:
        raise RuntimeError("Missing creds in .env")
    return e

def client(env, override_max=None, override_temp=None):
    params = {
        "temperature": env["temp"] if override_temp is None else override_temp,
        "max_new_tokens": env["max_new_tokens"] if override_max is None else override_max
    }
    return ModelInference(
        model_id=env["model"],
        credentials=Credentials(url=env["url"], api_key=env["api"]),
        project_id=env["proj"],
        params=params
    )

def call(mi, prompt):
    t0=time.time()
    r = mi.generate_text(prompt=prompt)
    dt = int((time.time()-t0)*1000)
    txt = r["results"][0].get("generated_text","") if isinstance(r,dict) and r.get("results") else str(r)
    return dt, txt

def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def run_once(env, max_tokens, style="baseline"):
    mi = client(env, override_max=max_tokens, override_temp=0.0)
    if style=="baseline":
        prompt = "You are a helpful assistant. Answer naturally in 23 sentences. Q: Give one energy-saving tip for ML workloads."
    else:
        # Hard brevity constraints to guarantee shrink
        prompt = ("ROLE: GREEN  energy- and cost-aware.\n"
                  "CONSTRAINTS: 1 short sentence, <= 18 words. No preface, no bullets, no code, no punctuation beyond a period.\n"
                  "TASK: Give one energy-saving tip for ML workloads.")
    dt, txt = call(mi, prompt)
    rec = {"style": style, "latency_ms": dt, "len": len(txt), "tokens_est": tokens_est(txt), "text": txt, "max_new_tokens": max_tokens}
    (LOGS/f"{style}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    out(f"[{style.upper()}] {dt}ms  {len(txt)} chars  est_toks={rec['tokens_est']} max_new={max_tokens}")
    return rec

def main():
    try:
        env = load_env()
        # Preflight ping
        _ = call(client(env), "ping")
        out("[OK] Preflight")

        # Pass 0: initial caps
        baseline = run_once(env, max_tokens=max(64, env["max_new_tokens"]), style="baseline")
        green    = run_once(env, max_tokens=min(48, baseline["max_new_tokens"]), style="green")

        def improvement(b, g):
            tok = round(100*(b["tokens_est"]-g["tokens_est"])/b["tokens_est"], 1)
            lat = round(100*(b["latency_ms"]-g["latency_ms"])/b["latency_ms"], 1)
            return tok, lat

        tok_imp, lat_imp = improvement(baseline, green)

        # Auto-tune if GREEN not shorter/faster
        passes = []
        passes.append({"tok_imp_%":tok_imp, "lat_imp_%":lat_imp, "green_max_new":green["max_new_tokens"]})
        if tok_imp < 10 or lat_imp < 0:
            # Up to 3 tightening rounds
            max_new = max(16, int(green["max_new_tokens"]*0.75))
            for _ in range(3):
                tuned = run_once(env, max_tokens=max_new, style="green")
                tok_imp, lat_imp = improvement(baseline, tuned)
                passes.append({"tok_imp_%":tok_imp, "lat_imp_%":lat_imp, "green_max_new":max_new})
                # Stop criteria: at least 15% tokens saved and non-negative latency improvement
                if tok_imp >= 15 and lat_imp >= 0: 
                    green = tuned
                    break
                # tighten further
                next_max = max(12, int(max_new*0.75))
                if next_max == max_new: next_max = max_new-1
                if next_max < 8: next_max = 8
                max_new = next_max
                green = tuned

        # Report
        report = {
            "summary": {
                "token_saving_%": round(100*(baseline["tokens_est"]-green["tokens_est"])/baseline["tokens_est"], 1),
                "latency_improve_%": round(100*(baseline["latency_ms"]-green["latency_ms"])/baseline["latency_ms"], 1),
                "baseline_max_new": baseline["max_new_tokens"],
                "green_final_max_new": green["max_new_tokens"],
            },
            "baseline": baseline,
            "green_final": green,
            "passes": passes
        }
        write(OUT/"report.json", report)

        with zipfile.ZipFile(ZIPF, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(OUT/"report.json", arcname="report.json")
            for tag in ["baseline","green"]:
                p = LOGS/f"{tag}.json"
                if p.exists(): z.write(p, arcname=f"logs/{tag}.json")
            z.writestr("README.txt","GREEN auto-tune artifact. Includes baseline, green, and report with improvement metrics.\n")

        out(f"[ZIP] {ZIPF}")
        print(json.dumps(report["summary"], ensure_ascii=False))
    except Exception as e:
        fp = f"B-{int(time.time())}"
        (OUT/"failure_fingerprint.txt").write_text(f"{fp}\n{traceback.format_exc()}", encoding="utf-8")
        print(json.dumps({"ok":False,"fingerprint":fp,"err":str(e)[:500]}))
        sys.exit(1)

if __name__ == "__main__":
    main()