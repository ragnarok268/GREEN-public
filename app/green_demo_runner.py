import subprocess, json
from pathlib import Path
ROOT=Path(r'C:\Users\Brandon Caylor\Desktop\hackathon')
py = r'C:\Users\Brandon Caylor\Desktop\hackathon\green\.venv\Scripts\python.exe'
cmd = [py, str(ROOT/'green'/'app'/'green_refine_runner.py')]
proc = subprocess.run(cmd, capture_output=True, text=True)
print(proc.stdout.strip())
fmt = subprocess.run([py, str(ROOT/'green'/'app'/'submission_format.py')], capture_output=True, text=True)
print(fmt.stdout.strip())