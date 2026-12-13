"""Render paper.html to the IRJET-template draft PDF.

Run from the project folder:  uv run --with playwright python paper/render.py
"""
import base64
import pathlib

from playwright.sync_api import sync_playwright

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / 'Sachin_Survey_Paper_IRJET_Preview.pdf'
LOGO = base64.b64encode((HERE / 'irjet_logo.png').read_bytes()).decode()
FONT = "font-family:Cambria,'Times New Roman',serif; -webkit-print-color-adjust:exact"

HEADER = f"""<div style="width:100%; padding:0 38px; box-sizing:border-box; {FONT}">
 <div style="display:flex; align-items:center; border-bottom:1px solid #444; padding-bottom:3px">
  <img src="data:image/png;base64,{LOGO}" style="height:34px; margin-right:8px">
  <div style="flex:1">
   <div style="display:flex; justify-content:space-between; font-size:12.5px; font-weight:bold">
    <span>International Research Journal of Engineering and Technology (IRJET)</span><span>e-ISSN: 2395-0056</span></div>
   <div style="display:flex; justify-content:space-between; font-size:10.5px; font-weight:bold; margin-top:2px">
    <span style="color:#777">Volume: ___ Issue: ___ | ______ 20__</span><span>www.irjet.net</span><span>p-ISSN: 2395-0072</span></div>
  </div></div></div>"""

SEP = '&nbsp;&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;&nbsp;'
FOOTER = f"""<div style="width:100%; padding:0 38px; box-sizing:border-box; {FONT}">
 <div style="border-top:1.5px solid #8b1a1a; padding-top:4px; font-size:10.5px; font-weight:bold">
  © 20__, IRJET{SEP}Impact Factor value: ___{SEP}ISO 9001:2008 Certified Journal{SEP}Page ___</div></div>"""

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.goto((HERE / 'paper.html').as_uri())
    page.wait_for_load_state('networkidle')
    page.pdf(path=str(OUT), format='A4', print_background=True, display_header_footer=True,
             header_template=HEADER, footer_template=FOOTER,
             margin={'top': '92px', 'bottom': '62px', 'left': '40px', 'right': '40px'})
    browser.close()
print(OUT)
