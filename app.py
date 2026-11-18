"""Crop insurance claim verification: mark the farm, enter the claim, get a verdict from live Sentinel-1 radar.

Run:  streamlit run app.py
"""
import io
from datetime import date, datetime
from pathlib import Path

import folium
import streamlit as st
from folium.plugins import Draw
from matplotlib.figure import Figure
from streamlit_folium import st_folium

from src.claim import verify_claim
from src.predict import check_farm, load_model, square_farm

MODEL_PATH = Path(__file__).parent / 'model' / 'flood_unet_S1.pt'
COLOURS = {'APPROVE': 'green', 'MANUAL REVIEW': 'orange', 'FLAG': 'red'}


def report_figure(r, d, info):
    """One A4 page: claim details, verdict and the radar evidence. Shown on screen and saved as the PDF report."""
    fig = Figure(figsize=(11.7, 8.3))
    fig.suptitle(f'Crop Insurance Claim Verification - {d["decision"]}', fontsize=16, color=COLOURS[d['decision']], y=0.97)
    lines = [f'{k}: {v}' for k, v in info.items() if v] + [
        f'Farm area: {r["area_ha"]:.2f} ha',
        f'Satellite: Sentinel-1 radar, before {r["pre_date"]:%d %b %Y}, after {r["post_date"]:%d %b %Y} (orbit {r["orbit"]})',
        f'Claimed loss: {d["claimed_%"]}%   |   Newly flooded (satellite): {d["satellite_%"]}% of the farm   |   '
        f'Radar coverage: {r["valid_frac"]:.0%}',
        f'Decision: {d["decision"]} - {d["reason"]}',
        f'Payout: Rs {d["payout_Rs"]:,}   (sum insured Rs {d["sum_insured_Rs"]:,})',
    ]
    fig.text(0.04, 0.9, '\n'.join(lines), va='top', fontsize=10.5, linespacing=1.7)
    panels = [(r['vv_pre'], 'Before (VV radar)', 'gray', -25, 0), (r['vv_post'], 'After (VV radar, dark = water)', 'gray', -25, 0),
              (r['p_post'], 'Water probability after (U-Net)', 'Blues', 0, 1),
              (r['new_flood'] + 0.4 * r['water_pre'], 'New flood (dark), water before (light)', 'Blues', 0, 1)]
    for i, (img, title, cmap, lo, hi) in enumerate(panels):
        ax = fig.add_axes([0.02 + i * 0.245, 0.1, 0.225, 0.42])
        ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi)
        ax.contour(r['farm'], levels=[0.5], colors='red', linewidths=1.5)
        ax.set_title(title, fontsize=9.5); ax.axis('off')
    fig.text(0.04, 0.03, f'Red outline = farm. Generated {datetime.now():%d %b %Y %H:%M}. The satellite estimate supports, '
             'not replaces, the loss assessment: FLAG and MANUAL REVIEW claims go to field inspection.', fontsize=8, color='gray')
    return fig


st.set_page_config(page_title='Claim Verification', page_icon='🛰️', layout='wide')
st.title('Crop Insurance Claim Verification')
st.caption('PMFBY localized calamity (inundation) · Sentinel-1 radar from Microsoft Planetary Computer · U-Net flood mapping')

if not MODEL_PATH.exists():
    st.error(f'Model not found. Copy flood_unet_S1.pt from the Kaggle output into {MODEL_PATH.parent}/ and reload.')
    st.stop()
try:
    model, ck = st.cache_resource(load_model)(MODEL_PATH)
except ValueError as e:
    st.error(str(e)); st.stop()

map_col, form_col = st.columns([3, 2], gap='large')
with map_col:
    st.subheader('1. Farm')
    c1, c2 = st.columns(2)
    lat = c1.number_input('Farm centre latitude', -60.0, 60.0, 32.03, format='%.5f')
    lon = c2.number_input('Farm centre longitude', -180.0, 180.0, 75.05, format='%.5f')
    st.caption('Draw the farm boundary with the polygon or rectangle tool. '
               'Without a drawing, the red 200 m × 200 m square (4 ha) around the centre is used.')
    m = folium.Map(location=[lat, lon], zoom_start=15, tiles='Esri.WorldImagery')
    folium.GeoJson(square_farm(lat, lon), style_function=lambda _: {'color': 'red', 'fill': False, 'weight': 2}).add_to(m)
    Draw(draw_options={'polyline': False, 'circle': False, 'marker': False, 'circlemarker': False}).add_to(m)
    drawn = (st_folium(m, height=480, use_container_width=True, returned_objects=['last_active_drawing']) or {}).get('last_active_drawing')
    farm = drawn['geometry'] if drawn else square_farm(lat, lon)

with form_col:
    st.subheader('2. Claim')
    with st.form('claim'):
        farmer = st.text_input('Farmer name')
        claim_no = st.text_input('Claim / policy number')
        crop = st.text_input('Crop', 'Paddy')
        si_per_ha = st.number_input('Sum insured (Rs per hectare, from the policy)', 0, 10_000_000, 50_000, step=1_000)
        claimed = st.slider('Claimed crop loss (%)', 0, 100, 80)
        c1, c2 = st.columns(2)
        pre = c1.date_input('Before the flood (from - to)', (date(2025, 4, 1), date(2025, 5, 31)))
        post = c2.date_input('After the flood (from - to)', (date(2025, 8, 26), date(2025, 9, 10)))
        go = st.form_submit_button('Verify claim', type='primary', use_container_width=True)

if go:
    if len(pre) != 2 or len(post) != 2 or pre[1] >= post[0]:
        st.error('Pick a start and an end date for both periods, with "before" ending before "after" starts.')
    else:
        with st.spinner('Fetching Sentinel-1 radar and mapping water (up to 2 minutes)...'):
            try:
                r = check_farm(model, ck, farm, f'{pre[0]}/{pre[1]}', f'{post[0]}/{post[1]}')
            except Exception as e:      # bad farm shape, no scenes, or network trouble: show it, don't crash the app
                st.error(f'Could not verify: {e}'); st.stop()
        d = verify_claim(claimed, r['satellite_pct'], r['valid_frac'], r['area_ha'], si_per_ha)
        st.session_state.result = r, d, {'Farmer': farmer, 'Claim no.': claim_no, 'Crop': crop}

if 'result' in st.session_state:
    r, d, info = st.session_state.result
    st.subheader('3. Result')
    st.markdown(f'## :{COLOURS[d["decision"]]}[{d["decision"]}]\n{d["reason"]}')
    cols = st.columns(5)
    cols[0].metric('Claimed loss', f'{d["claimed_%"]}%')
    cols[1].metric('Newly flooded (satellite)', f'{d["satellite_%"]}%')
    cols[2].metric('Radar coverage', f'{r["valid_frac"]:.0%}')
    cols[3].metric('Farm area', f'{r["area_ha"]:.2f} ha')
    cols[4].metric('Payout', f'Rs {d["payout_Rs"]:,}')
    fig = report_figure(r, d, info)
    st.pyplot(fig)
    pdf = io.BytesIO()
    fig.savefig(pdf, format='pdf')
    st.download_button('Download PDF report', pdf.getvalue(), file_name=f'claim_{info["Claim no."] or "report"}.pdf',
                       mime='application/pdf')
