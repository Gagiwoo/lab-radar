"""Render langchain_description_ko.md to an A4 PDF with headless Chromium.

Usage: python docs/submission/build_pdf.py
Needs: pip install markdown, and Playwright with Chromium.
"""

from __future__ import annotations

from pathlib import Path

import json
import subprocess

import markdown

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "langchain_description_ko.md"
TARGET = HERE / "langchain_description_ko.pdf"

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;700&family=JetBrains+Mono&display=swap');
@page { size: A4; margin: 18mm 17mm 18mm 17mm; }
body { font-family: 'Noto Sans KR', 'WenQuanYi Zen Hei', sans-serif; font-size: 10.2pt;
       line-height: 1.62; color: #1c2430; }
h1 { font-size: 26pt; margin: 0 0 4pt; color: #0b3d5c; }
h1 + p { font-size: 12.5pt; color: #33506a; margin-top: 0; }
h2 { break-before: auto; font-size: 15pt; color: #0b3d5c; border-bottom: 2px solid #d5e3ee; padding-bottom: 3pt;
     margin-top: 20pt; break-after: avoid; }
h3 { font-size: 12pt; color: #174e72; margin-top: 14pt; break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0 12pt; font-size: 9.4pt;
        break-inside: avoid; }
th, td { border: 1px solid #cfdbe6; padding: 4pt 6pt; vertical-align: top; text-align: left; }
th { background: #eef4f9; }
code { font-family: 'JetBrains Mono', monospace; font-size: 8.8pt; background: #f2f5f8;
       padding: 0 3pt; border-radius: 3px; }
pre { background: #f2f5f8; padding: 8pt 10pt; border-radius: 5px; font-size: 8.6pt;
      line-height: 1.45; break-inside: avoid; white-space: pre-wrap; }
pre code { background: none; padding: 0; }
img { max-width: 100%; border: 1px solid #cfdbe6; border-radius: 6px; margin-top: 6pt; }
blockquote { border-left: 3px solid #9cc0da; margin-left: 0; padding-left: 10pt; color: #33506a; }
hr { border: none; border-top: 1px solid #e3ebf2; margin: 14pt 0; }
em { color: #4a6378; }
"""


def main() -> None:
    body = markdown.markdown(SOURCE.read_text(encoding="utf-8"), extensions=["tables", "fenced_code"])
    html = f"<!doctype html><html lang='ko'><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"
    page_file = HERE / "_description.html"
    page_file.write_text(html, encoding="utf-8")
    footer = ("<div style='font-size:8px;width:100%;text-align:center;color:#789'>"
              "Lab-Radar · <span class='pageNumber'></span> / <span class='totalPages'></span></div>")
    options = {"path": str(TARGET), "format": "A4", "printBackground": True, "displayHeaderFooter": True,
               "headerTemplate": "<span></span>", "footerTemplate": footer,
               "margin": {"top": "16mm", "bottom": "16mm", "left": "16mm", "right": "16mm"}}
    try:
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:  # Node's Playwright instead
            script = (
                "const { chromium } = require('playwright');(async()=>{const b=await chromium.launch();"
                "const p=await b.newPage();await p.goto(%s,{waitUntil:'networkidle'});"
                "await p.evaluate(()=>document.fonts.ready);await p.pdf(%s);await b.close();})();"
                % (json.dumps(page_file.as_uri()), json.dumps(options))
            )
            subprocess.run(["node", "-e", script], check=True)
        else:
            with sync_playwright() as p:
                browser = p.chromium.launch()
                page = browser.new_page()
                page.goto(page_file.as_uri(), wait_until="networkidle")
                page.evaluate("document.fonts.ready")
                page.pdf(path=options["path"], format="A4", print_background=True, display_header_footer=True,
                         header_template=options["headerTemplate"], footer_template=footer, margin=options["margin"])
                browser.close()
    finally:
        page_file.unlink(missing_ok=True)
    print(TARGET)


if __name__ == "__main__":
    main()
