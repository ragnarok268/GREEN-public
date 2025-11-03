# G.R.E.E.N. — Gated Reduction for Energy & Emissions in iNference
Drop-in controller that skips redundant reasoning to cut calls/tokens → kWh → L → CO₂. No model retraining.

## Run
- Recommended: Right-click this script → Run with PowerShell.
- Or paste into a PowerShell window; it will proceed without relaunch.

### Optional: IBM watsonx
$env:USE_WATSONX="1"
$env:WATSONX_API_KEY="..."
$env:WATSONX_URL="https://us-south.ml.cloud.ibm.com"
$env:WATSONX_PROJECT_ID="..."
$env:WATSONX_MODEL="ibm/granite-13b-chat-v2"