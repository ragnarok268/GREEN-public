import os, sys, json, time
from dotenv import load_dotenv
from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import ModelInference
load_dotenv(dotenv_path=r'C:\Users\Brandon Caylor\Desktop\hackathon\.env')
api=os.getenv('WATSONX_API_KEY'); proj=os.getenv('WATSONX_PROJECT_ID'); url=os.getenv('WATSONX_URL'); model=os.getenv('WATSONX_MODEL')
try:
    mi = ModelInference(model_id=model, credentials=Credentials(url=url, api_key=api), project_id=proj, params={"temperature":0,"max_new_tokens":8})
    t0=time.time(); r=mi.generate_text(prompt='ping'); dt=int((time.time()-t0)*1000)
    print(json.dumps({"ok":True,"latency_ms":dt}))
except Exception as e:
    print(json.dumps({"ok":False,"err":str(e)[:300]})); sys.exit(1)