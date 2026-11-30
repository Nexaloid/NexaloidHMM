"""Extract and sanity-check the annotator page without a browser."""
from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
html = (HERE / "index.html").read_text(encoding="utf-8")

print("html chars:", len(html))
print("closes html:", html.count("</html>") == 1)
print("script src refs:", re.findall(r'script src="([^"]+)"', html))
blocks = re.findall(r"<script>(.*?)</script>", html, re.S)
print("inline blocks:", len(blocks), "sizes:", [len(b) for b in blocks])
(HERE / "_extracted.js").write_text(blocks[-1], encoding="utf-8", newline="\n")

# Structural checks on the code itself: the damage I took earlier was a function replaced by
# a stray token, so assert every function referenced is actually defined.
js = blocks[-1]
defined = set(re.findall(r"function (\w+)\(", js))
called = set(re.findall(r"(?<![.\w])(\w+)\(", js))
builtin = {"function", "if", "for", "while", "switch", "catch", "return", "Number", "Set", "Map", "JSON", "Math", "Array", "String", "confirm", "parseFloat"}
print("defined:", sorted(defined))
missing = sorted(name for name in called - defined - builtin if not name.startswith(("document", "window")))
print("called-but-undefined:", missing)
print("stray 'placeholder' as a statement:", bool(re.search(r"^\s*placeholder\s*$", js, re.M)))
print("goldFor present:", "function goldFor(row)" in js)
print("template-array bug present:", "${rows}" in js)
