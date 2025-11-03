import json, subprocess, sys, os
from pathlib import Path
import streamlit as st

ROOT=Path(r'C:\Users\Brandon Caylor\Desktop\hackathon'); OUT=Path(r'C:\Users\Brandon Caylor\Desktop\hackathon\green'); APP=Path(r'C:\Users\Brandon Caylor\Desktop\hackathon\green\app'); LOGS=Path(r'C:\Users\Brandon Caylor\Desktop\hackathon\green\logs'); ZIPF=Path(r'C:\Users\Brandon Caylor\Desktop\hackathon\green\green_artifact.zip')
PY = Path(r'C:\Users\Brandon Caylor\Desktop\hackathon\green\.venv\Scripts\python.exe')
RUNNER = APP/'green_refine_runner.py'

st.set_page_config(page_title='GREEN Suite', layout='centered')
st.title('G.R.E.E.N  Energy-aware Middleware')

def load_report():
    p = OUT/'report.json'
    if p.exists():
        return json.loads(p.read_text(encoding='utf-8'))
    return None

col1, col2 = st.columns(2)
with col1:
    if st.button('Run suite (100% valid)'):
        st.info('Running suite  please wait...')
        try:
            # run synchronously so UI waits; stream output to UI
            proc = subprocess.run([str(PY), str(RUNNER)], cwd=str(APP), capture_output=True, text=True)
            st.code(proc.stdout or '(no stdout)')
            if proc.returncode != 0:
                st.error(f'Runner exit code {proc.returncode}')
            else:
                st.success('Suite finished.')
        except Exception as e:
            st.exception(e)
with col2:
    if st.button('Refresh report'):
        st.experimental_rerun()

rep = load_report()
if rep:
    s = rep['summary']
    st.subheader('Summary')
    st.json(s)
    st.download_button('Download artifact ZIP', data=ZIPF.read_bytes(), file_name='green_artifact.zip')
    st.subheader('By Task (sample)')
    for r in rep['by_task'][:6]:
        st.write(f"**{r['task']}**")
        st.write(f" valid: {r['valid']}  token_saving_%: {r['token_saving_%']}  latency_improve_%: {r['latency_improve_%']}")
else:
    st.warning('No report.json yet. Click **Run suite** to generate.')