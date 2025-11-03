import json, time
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(r'C:\Users\Brandon Caylor\Desktop\hackathon')
OUT  = Path(r'C:\Users\Brandon Caylor\Desktop\hackathon\green')
LOGS = Path(r'C:\Users\Brandon Caylor\Desktop\hackathon\green\logs')
REPORT = OUT / "report.json"

st.set_page_config(page_title="GREEN Dashboard", layout="wide")
st.title("GREEN  Energy/Cost-Aware Middleware")

def load_report():
    if not REPORT.exists():
        return None
    try:
        with REPORT.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        return {"error": str(e)}

rep = load_report()

col1, col2, col3, col4 = st.columns(4)
if rep and "summary" in rep:
    s = rep["summary"]
    col1.metric("Tasks", s.get("tasks", "-"))
    col2.metric("Valid rate", f"{s.get('valid_rate_%','-')}%")
    col3.metric("Token saving (meansd)", f"{s.get('token_saving_%_mean','-')}%  {s.get('token_saving_%_stdev','-')}")
    col4.metric("Latency improve (meansd)", f"{s.get('latency_improve_%_mean','-')}%  {s.get('latency_improve_%_stdev','-')}")
else:
    col1.write("No report.json found yet. Run the suite below.")

st.divider()
st.subheader("Per-task results")

def to_df(rep):
    rows=[]
    for r in rep.get("by_task", []):
        rows.append({
            "task": r["task"],
            "token_saving_%": r["token_saving_%"],
            "latency_improve_%": r["latency_improve_%"],
            "valid": r["valid"],
            "baseline_tokens_est_avg": r["baseline_tokens_est_avg"],
            "green_tokens_est_avg": r["green_tokens_est_avg"],
            "baseline_latency_ms_avg": r["baseline_latency_ms_avg"],
            "green_latency_ms_avg": r["green_latency_ms_avg"],
        })
    return pd.DataFrame(rows)

if rep and "by_task" in rep:
    df = to_df(rep)
    st.dataframe(df, use_container_width=True)
else:
    st.info("No task details available yet.")

st.divider()
st.subheader("Actions")

colA, colB, colC = st.columns(3)
with colA:
    if st.button("Re-run: 12-task Suite (submit_runner)"):
        st.toast("Running suite ... check terminal window.", icon="")
        st.write("Use the launcher script to run the suite (kept outside Streamlit process).")

with colB:
    if st.button("Re-run: Refine to 100% (refine_runner)"):
        st.toast("Running refine ... check terminal window.", icon="")
        st.write("Use the launcher script to run the refine (kept outside Streamlit process).")

with colC:
    if st.button("Refresh dashboard"):
        st.experimental_rerun()

st.caption("Reports read from green/report.json. Logs in green/logs/*.json. Artifact at green/green_artifact.zip.")