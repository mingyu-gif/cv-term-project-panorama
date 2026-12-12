#!/usr/bin/env python3
"""Build report/report_CV.pdf from report/report.md (pandoc -> HTML -> headless Chrome print).

    python tools/build_report.py [--md report/report.md] [--out report/report_CV.pdf]
    python tools/build_report.py --docx        # editable Word file report/report.docx

Figures are referenced from the Markdown with paths relative to the report folder and embedded in the
HTML. The page count is printed so the 10-page limit can be checked.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CSS = """
@page { size: A4; margin: 14mm 13mm 14mm 13mm; }
body { font-family: 'Noto Sans CJK KR', 'Noto Sans KR', sans-serif; font-size: 9.2pt; line-height: 1.5;
       color: #111; max-width: none; margin: 0;
       word-break: keep-all; overflow-wrap: break-word; }   /* Korean: break lines between words only */
h1 { font-size: 15pt; margin: 0 0 4px 0; }
h2 { font-size: 11.5pt; margin: 12px 0 4px 0; border-bottom: 1px solid #bbb; padding-bottom: 2px; }
h3 { font-size: 10pt; margin: 9px 0 3px 0; }
p, li { margin: 2px 0; }
ul, ol { margin: 2px 0 4px 0; padding-left: 18px; }
table { border-collapse: collapse; margin: 4px 0 8px 0; font-size: 8pt; width: 100%; }
th, td { border: 1px solid #bbb; padding: 3px 6px; text-align: left; vertical-align: top; line-height: 1.45; }
th { background: #f0f0f0; }
td.num { text-align: right; white-space: nowrap; }
img { max-width: 100%; }
figure { margin: 4px 0 8px 0; text-align: center; page-break-inside: avoid; }
figcaption { font-size: 8pt; color: #444; }
code { font-size: 8pt; white-space: nowrap; }
.small { font-size: 8pt; color: #444; }
h2, h3 { break-after: avoid; page-break-after: avoid; }
table, figure { break-inside: avoid; page-break-inside: avoid; }
"""


def md_for_docx(text):
    """Turn the raw-HTML figures and small paragraphs of report.md into plain Markdown, which pandoc
    can put into a Word file (raw HTML is dropped by the docx writer)."""
    import re
    def fig(m):
        src, style, cap = m.group(1), m.group(2) or "", m.group(3)
        width = re.search(r"width:\s*(\d+)%", style)
        attr = f"{{width={width.group(1)}%}}" if width else "{width=100%}"
        return f"\n\n![{cap}]({src}){attr}\n\n"
    text = re.sub(r'<div[^>]*>|</div>', "\n", text)
    text = re.sub(r'<figure[^>]*>\s*<img src="([^"]+)"(?: style="([^"]*)")?>\s*<figcaption>(.*?)</figcaption>\s*</figure>',
                  fig, text, flags=re.S)
    text = re.sub(r'<p class="small">(.*?)</p>', lambda m: m.group(1), text, flags=re.S)
    text = text.replace("<br>", "  \n").replace("<b>", "**").replace("</b>", "**")
    text = text.replace("<code>", "`").replace("</code>", "`")
    return text


def build_docx(md, out):
    tmp = md.parent / "_report_docx.md"
    tmp.write_text(md_for_docx(md.read_text(encoding="utf-8")), encoding="utf-8")
    cmd = ["pandoc", tmp.name, "-o", str(out.resolve()), "-f", "markdown+pipe_tables+implicit_figures",
           "--resource-path", "."]
    ref = md.parent / "reference.docx"          # A4, narrow margins, 9 pt, Korean font (close to the PDF)
    if ref.exists():
        cmd += ["--reference-doc", ref.name]
    subprocess.run(cmd, cwd=md.parent, check=True)
    tmp.unlink()
    print(f"{out}: Word file (open in Word, LibreOffice or Google Docs to edit)")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--md", default=str(ROOT / "report" / "report.md"))
    ap.add_argument("--out", default=None, help="default: report/report_CV.pdf for report.md, else <md>.pdf (or .docx with --docx)")
    ap.add_argument("--docx", action="store_true", help="write an editable Word file instead of a PDF")
    a = ap.parse_args(argv)
    md = Path(a.md)
    if a.docx:
        return build_docx(md, Path(a.out) if a.out else md.with_suffix(".docx"))
    out = Path(a.out) if a.out else (md.parent / "report_CV.pdf" if md.name == "report.md" else md.with_suffix(".pdf"))
    for tool in ("pandoc",):
        if shutil.which(tool) is None:
            sys.exit(f"{tool} not found")
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if chrome is None:
        sys.exit("google-chrome / chromium not found (needed to print the HTML to PDF)")
    css = md.parent / "_report.css"
    css.write_text(CSS, encoding="utf-8")
    html = md.with_suffix(".html")
    subprocess.run(["pandoc", str(md.name), "-o", str(html.name), "--standalone", "--embed-resources",
                    "--css", css.name, "--metadata", "title= ", "-f", "markdown+pipe_tables+implicit_figures"],
                   cwd=md.parent, check=True)
    subprocess.run([chrome, "--headless", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
                    f"--print-to-pdf={out.resolve()}", html.resolve().as_uri()], check=True,
                   capture_output=True)
    pages = subprocess.run(["pdfinfo", str(out)], capture_output=True, text=True).stdout
    n = [l for l in pages.splitlines() if l.startswith("Pages:")]
    print(f"{out}: {n[0] if n else '?'} (limit: 10 pages)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
