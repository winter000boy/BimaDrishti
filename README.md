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
model/                  trained U-Nets from Kaggle; the app uses flood_unet_S1.pt (radar only)
results/                results.csv, iou_by_country.csv, simulated_claims.csv from Kaggle
results/figures/        the Kaggle output .png figures
notebooks/              01_explore_data.ipynb (data check), 02_flood_claim_verification.ipynb (training, on Kaggle)
datasets/               dataset links and the country of each Sen1Floods11 chip
research_papers/        top 10 IEEE papers (01 = most relevant) and 00_PAPER_LIST.txt with links
docs/synopsis/          BE synopsis (.docx) and its figures
docs/report/            project report: report.pdf and its LaTeX source report.tex (pdflatex report.tex, twice)
docs/paper/             survey paper in the IRJET template (.pdf, .docx, .html source; Sachin_Survey_Paper_IRJET.pdf
                        is the Google Docs version)
docs/presentations/     Review I proposal and Final Review decks (.pptx), and the original Review I (.pdf)
docs/demo_video/        narrated demo video (.mp4)
docs/templates_and_samples/  college templates and other teams' samples used as formats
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
