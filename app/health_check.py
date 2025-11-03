import os, json, re, sys, time
from pathlib import Path

def result(**kw):
    print(json.dumps(kw))
    sys.exit(0)

def main():
    ok = False
    engine = "dummy"
    resolved_model = None
    err = None

    use_wx = os.getenv("USE_WATSONX","0") == "1"
    if not use_wx:
        result(ok=True, engine="dummy", resolved_model=None, msg="USE_WATSONX=0")

    try:
        from ibm_watsonx_ai import Credentials
        from ibm_watsonx_ai.foundation_models import ModelInference
    except Exception as e:
        result(ok=False, engine="dummy", err="import_or_auth", msg=str(e))

    url   = os.getenv("WATSONX_URL","https://us-south.ml.cloud.ibm.com")
    apikey= os.getenv("WATSONX_API_KEY","")
    pid   = os.getenv("WATSONX_PROJECT_ID",None)
    model = os.getenv("WATSONX_MODEL","ibm/granite-3-2-8b-instruct")

    try:
        creds = Credentials(url=url, api_key=apikey)
        mi = ModelInference(
            model_id=model,
            credentials=creds,
            project_id=pid,
            params={
                "max_new_tokens": int(os.getenv("WATSONX_MAX_NEW_TOKENS","256")),
                "temperature": float(os.getenv("WATSONX_TEMPERATURE","0")),
            },
        )
        t0 = time.time()
        resp = mi.generate_text(prompt="ping")
        engine = "watsonx"
        ok = True
        resolved_model = model
        result(ok=ok, engine=engine, resolved_model=resolved_model, latency_ms=int((time.time()-t0)*1000))
    except Exception as e:
        msg = str(e)
        m = re.findall(r"\['([^]]+)'\]", msg)  # try to capture supported list
        candidates = []
        if m:
            for blk in m:
                # split by quotes/commas
                for item in re.findall(r"'([^']+)'", "['"+blk+"']"):
                    candidates.append(item)
        # Choose a good chat/instruct model if present
        pick = None
        prefer = [
            "ibm/granite-3-2-8b-instruct",
            "ibm/granite-3-3-8b-instruct",
            "ibm/granite-3-8b-instruct",
            "mistralai/mistral-medium-2505",
            "meta-llama/llama-3-1-8b",
            "meta-llama/llama-3-3-70b-instruct",
        ]
        for p in prefer:
            if p in candidates:
                pick = p
                break
        if pick:
            try:
                creds = Credentials(url=url, api_key=apikey)
                mi = ModelInference(model_id=pick, credentials=creds, project_id=pid, params={"max_new_tokens":256,"temperature":0})
                _ = mi.generate_text(prompt="ping")
                result(ok=True, engine="watsonx", resolved_model=pick, note="auto-resolved")
            except Exception as e2:
                result(ok=False, engine="dummy", err="supported_but_failed", msg=str(e2))
        else:
            result(ok=False, engine="dummy", err="unsupported_model", msg=msg)

if __name__ == "__main__":
    main()