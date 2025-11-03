import json, pathlib
import pandas as pd
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPORT = ROOT / "report.json"

st.set_page_config(page_title="GREEN Results", page_icon="🌱", layout="wide")

st.title("🌱 GREEN - Energy/Cost-Aware Middleware Results")

if not REPORT.exists():
    st.error(f"report.json not found at: {REPORT}")
    st.stop()

with REPORT.open(encoding="utf-8") as f:
    rep = json.load(f)

summary = rep.get("summary", {})
by_task = rep.get("by_task", [])

valid = float(summary.get("valid_rate_%", 0)) >= 100.0
k1, k2, k3, k4 = st.columns(4)
k1.metric("Tasks", int(summary.get("tasks", 0)))
k2.metric("Valid rate", f"{summary.get('valid_rate_%',0):.1f}%")
k3.metric("Token saving (mean±σ)", f"{summary.get('token_saving_%_mean',0):.1f} ± {summary.get('token_saving_%_stdev',0):.1f}%")
k4.metric("Latency improve (mean±σ)", f"{summary.get('latency_improve_%_mean',0):.1f} ± {summary.get('latency_improve_%_stdev',0):.1f}%")

if not valid:
    st.warning("Validation < 100% - middleware clamp or caps regressed. Re-run refine script.")

# Table
df = pd.DataFrame(by_task)
show_cols = [
    "task",
    "token_saving_%",
    "latency_improve_%",
    "baseline_tokens_est_avg",
    "green_tokens_est_avg",
    "baseline_latency_ms_avg",
    "green_latency_ms_avg",
    "green_max_new_final",
    "valid",
]
df = df[show_cols].rename(columns={
    "token_saving_%":"token_saving_%", "latency_improve_%":"latency_improve_%"
})
st.dataframe(df, use_container_width=True)

# Charts
c1, c2 = st.columns(2)
with c1:
    st.subheader("Token Saving by Task (%)")
    st.bar_chart(df.set_index("task")["token_saving_%"])
with c2:
    st.subheader("Latency Improvement by Task (%)")
    st.bar_chart(df.set_index("task")["latency_improve_%"])

# Back-of-envelope savings (relative)
st.markdown("### Relative Savings Estimator")
colA, colB = st.columns(2)
with colA:
    calls = st.number_input("Monthly calls", 1_000, 100_000_000, 1_000_000, step=1000)
    baseline_tok = st.number_input("Baseline avg output tokens", 50, 2000, int(df["baseline_tokens_est_avg"].mean()), step=10)
with colB:
    saving = float(summary.get("token_saving_%_mean", 0))/100.0
    green_tok = max(1, int(round(baseline_tok * (1 - saving))))
    st.write(f"**Estimated GREEN output tokens:** ~{green_tok} per call")
    st.write(f"**Relative token reduction:** {saving*100:.1f}%")

st.info("Estimator shows *relative* savings using token counts; plug your real provider pricing for pandas==2.2.2$.")