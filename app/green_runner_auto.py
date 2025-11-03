import os, sys, time, json, zipfile, re
from pathlib import Path
from dotenv import load_dotenv
from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import ModelInference

ROOT = Path(r'C:\Users\Brandon Caylor\Desktop\hackathon'); OUT=Path(r'C:\Users\Brandon Caylor\Desktop\hackathon\green'); LOGS=Path(r'C:\Users\Brandon Caylor\Desktop\hackathon\green\logs'); ZIPF=Path(r'C:\Users\Brandon Caylor\Desktop\hackathon\green\green_artifact.zip'); ENVF=Path(r'C:\Users\Brandon Caylor\Desktop\hackathon\.env')
load_dotenv(dotenv_path=ENVF)

def out(msg): print(msg, flush=True)

def creds_ok():
    a,b = os.getenv('WATSONX_API_KEY'), os.getenv('WATSONX_PROJECT_ID')
    return bool(a and b and a!='REPLACE_ME' and b!='REPLACE_ME')

def make_client(model=None):
    return ModelInference(
        model_id=model or os.getenv('WATSONX_MODEL'),
        credentials=Credentials(url=os.getenv('WATSONX_URL'), api_key=os.getenv('WATSONX_API_KEY')),
        project_id=os.getenv('WATSONX_PROJECT_ID'),
        params={"temperature":float(os.getenv('WATSONX_TEMPERATURE','0')),"max_new_tokens":int(os.getenv('WATSONX_MAX_NEW_TOKENS','64'))}
    )

def wx_call(mi, prompt):
    t0=time.time()
    r=mi.generate_text(prompt=prompt)
    dt=int((time.time()-t0)*1000)
    if isinstance(r,dict) and r.get('results'):
        txt=r['results'][0].get('generated_text','')
    else:
        txt=str(r)
    return {'latency':dt,'text':txt}

def run_once():
    if not creds_ok():
        out('[FAIL] Missing credentials.'); sys.exit(1)
    mi=make_client()
    pre=wx_call(mi,'ping')
    out(f'[OK] Preflight {pre["latency"]}ms')

    prompts=[
        ('baseline','You are a helpful assistant. Answer briefly. Q: Give one energy-saving ML tip.'),
        ('green','You are GREEN, an energy-cost-aware assistant. Q: Give one energy-saving ML tip.')
    ]
    results=[]
    for tag,p in prompts:
        r=wx_call(mi,p)
        rec={'phase':tag,'latency':r['latency'],'len':len(r['text']),'text':r['text'],'tokens_est':max(1,len(r['text'])//4)}
        (LOGS/f'{tag}.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding='utf-8')
        out(f'[{tag.upper()}] {r["latency"]}ms  {len(r["text"])} chars')
        results.append(rec)

    baseline,green=results
    tok_imp=round(100*(baseline['tokens_est']-green['tokens_est'])/baseline['tokens_est'],1)
    lat_imp=round(100*(baseline['latency']-green['latency'])/baseline['latency'],1)
    report={'summary':{'token_saving_%':tok_imp,'latency_improve_%':lat_imp},'runs':results}
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    with zipfile.ZipFile(ZIPF,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(OUT/'report.json',arcname='report.json')
        for tag in ['baseline','green']:
            z.write(LOGS/f'{tag}.json',arcname=f'logs/{tag}.json')
        z.writestr('README.txt','AutoGREEN artifact with preflight, baseline, and green runs.')
    out(f'[ZIP] {ZIPF}')
    out(json.dumps(report['summary']))
if __name__=='__main__':
    try: run_once()
    except Exception as e: out(f'[FAIL] {e}')