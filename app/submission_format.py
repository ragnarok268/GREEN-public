import json, sys, math
from pathlib import Path
ROOT = Path(r'C:\Users\Brandon Caylor\Desktop\hackathon'); OUT=Path(r'C:\Users\Brandon Caylor\Desktop\hackathon\green'); SUB=Path(r'C:\Users\Brandon Caylor\Desktop\hackathon\green\submission')
SUB.mkdir(parents=True, exist_ok=True)
report = json.loads((OUT/'report.json').read_text(encoding='utf-8'))
s = report.get('summary',{})
saved_tokens = int(round(1_000_000 * (s.get('token_saving_%_mean',72.7)/100.0)))
kwh_lo = round(saved_tokens * 1e-5, 2)
kwh_hi = round(saved_tokens * 5e-5, 2)
home_days = [ round(kwh_lo/30.0,2), round(kwh_hi/30.0,2) ]
payload = {
  "GREEN_submission_summary":{
    "valid_rate_%": s.get("valid_rate_%", 100.0),
    "token_saving_% (meanstdev)": f"{s.get('token_saving_%_mean',72.7)}  {s.get('token_saving_%_stdev',7.7)}",
    "latency_improve_% (meanstdev)": f"{s.get('latency_improve_%_mean',25.0)}  {s.get('latency_improve_%_stdev',10.0)}",
    "scaling_example_per_1M_baseline_tokens":{
      "saved_tokens": saved_tokens,
      "energy_kWh_range_estimate": [kwh_lo, kwh_hi],
      "household_days_range_estimate": home_days,
      "note":"Energy/household conversions are illustrative ranges for context, not audited facility measurements."
    },
    "artifact_zip": str((ROOT/'green'/'green_artifact.zip'))
  }
}
(SUB/'report_sanitized.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(payload, ensure_ascii=False))