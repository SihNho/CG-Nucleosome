"""Make a single-file copy of the report with every image and video embedded.

    python build_standalone.py            -> stage2_pmf_report_standalone.html

The source page (stage2_pmf_report.html) references files under ppt_assets/ by relative path.
This copy replaces each src="..." with a base64 data URI and adds the document skeleton, so the
one .html file can be opened, mailed or copied anywhere without the folder. Fonts still come from
Google Fonts when online; offline it falls back to the system Korean font.
"""
import base64
import mimetypes
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "stage2_pmf_report.html")
OUT = os.path.join(HERE, "stage2_pmf_report_standalone.html")


def to_data_uri(m):
    path = os.path.join(HERE, m.group(2))
    mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
    data = base64.b64encode(open(path, "rb").read()).decode("ascii")
    return f'{m.group(1)}="data:{mime};base64,{data}"'


html = open(SRC, encoding="utf-8").read()
html = re.sub(r'(src)="((?!data:|https?:)[^"]+)"', to_data_uri, html)
k = html.index("<main>")
head, body = html[:k], html[k:]  # title, meta, font link and style go in <head>
charset = "" if "<meta charset" in head else "<meta charset=\"utf-8\">\n"
doc = ("<!doctype html>\n<html lang=\"ko\">\n<head>\n" + charset +
       "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">\n"
       f"{head}\n</head>\n<body>\n{body}\n</body>\n</html>\n")
open(OUT, "w", encoding="utf-8").write(doc)
print(f"{OUT}: {os.path.getsize(OUT) / 1e6:.1f} MB")
