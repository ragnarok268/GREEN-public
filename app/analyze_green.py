import json, pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; LOGS=ROOT/"logs"; DATA=ROOT/"data"
def load(m): return [json.loads(l) for l in (LOGS/f"{m}_run.jsonl").open("r",encoding="utf-8")]
fac=json.load((DATA/"factors.json").open("r",encoding="utf-8"))
b=pd.DataFrame(load("baseline")); g=pd.DataFrame(load("green"))
calls_b,calls_g=int(b.passes_made.sum()),int(g.passes_made.sum())
toks_b,toks_g=int(b.tokens_total.sum()),int(g.tokens_total.sum())
call_red=1-(calls_g/calls_b); tok_red=1-(toks_g/toks_b)
b_wh,g_wh=float(b.wh.sum()),float(g.wh.sum()); kwh=(b_wh-g_wh)/1000.0
if kwh<0 and abs(kwh)<1e-6: kwh=0
water=kwh*1000*fac["liters_per_kwh"]; co2=kwh*1000*fac["kgco2_per_kwh"]; days=(kwh*1000)/fac["kwh_per_day"]
rep={"calls_baseline":calls_b,"calls_green":calls_g,"call_reduction_pct":round(call_red,4),
     "tokens_baseline":toks_b,"tokens_green":toks_g,"token_reduction_pct":round(tok_red,4),
     "kWh_saved":round(kwh,6),"water_L_saved":round(water,3),"co2_kg_avoided":round(co2,3),"household_days":round(days,1)}
(ROOT/"report.json").write_text(json.dumps(rep,indent=2),encoding="utf-8")
print("\n=== G.R.E.E.N. Summary ===")
print(f"Calls: {calls_b}→{calls_g} ({call_red:.1%}) | Tokens: {toks_b}→{toks_g} ({tok_red:.1%})")
print(f"Energy: {kwh:,.4f} kWh | Water: {water:,.1f} L | CO₂: {co2:,.1f} kg | Days: {days:,.1f}")
print("Artifacts: report.json, logs/*.jsonl\n")