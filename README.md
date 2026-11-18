# Crop Insurance Claim Verification Using Satellite Images

An officer marks a farm on the map and enters a PMFBY flood (inundation) claim. The app downloads Sentinel-1 radar
images of the farm from before and after the flood (Microsoft Planetary Computer, free, no login), maps the water with
the trained U-Net and compares the newly flooded share of the farm with the claimed loss:

| Claimed % minus satellite % | Decision |
|---|---|
| 15 points or less | APPROVE (payout = area × sum insured per ha × claimed %) |
| more than 30 points | FLAG (over-claim suspected) |
| in between, or radar covers under 80% of the farm | MANUAL REVIEW |

## Folders

```
app.py                  Streamlit web app
src/predict.py          radar download + U-Net flood mapping for one farm
src/claim.py            claim decision and payout
tests/test_core.py      offline checks
model/                  flood_unet_S1.pt from the Kaggle output goes here (the app uses only this one)
results/                results.csv, iou_by_country.csv, simulated_claims.csv from Kaggle (for the report)
results/figures/        the Kaggle output .png figures (for the report and PPT)
notebooks/              02_flood_claim_verification.ipynb trains the models on Kaggle
synopsis/               BE synopsis (.docx)
```

## Run

First time only (needs Python 3.12; `uv` is faster but plain `pip` works too):

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Then:

```bash
.venv/bin/streamlit run app.py
```

It opens in the browser. The default farm and dates are a real case, the August 2025 Ravi flood near Dera Baba Nanak,
Gurdaspur, so clicking **Verify claim** straight away gives a full result. For another farm, enter its centre
coordinates or draw its boundary, and pick a "before" period ending before the flood and an "after" period starting on
the flood date. The internet must be on. One check takes from 10 seconds to 2 minutes, depending on Planetary Computer.

Checks (no internet needed):

```bash
.venv/bin/python tests/test_core.py
```
