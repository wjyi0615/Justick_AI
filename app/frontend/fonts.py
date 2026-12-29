"""Split the site's font into the common characters and the rest, both as WOFF2.

    pip install fonttools==4.67.0 brotli==1.2.1
    python app/frontend/fonts.py NotoSansKR-Medium.ttf

The source TTF is in the history of this repository at 1fd3618, under app/frontend/public/fonts/.
"""
import sys
from pathlib import Path

from fontTools import subset

OUT = Path(__file__).parent / "public" / "fonts"
# The 2,350 syllables of KS X 1001 cover ordinary Korean text.
SYLLABLES = {ord(bytes([row, cell]).decode("euc-kr")) for row in range(0xB0, 0xC9) for cell in range(0xA1, 0xFF)}
# Latin, punctuation, arrows, shapes and Korean brackets, as in the core face of src/style.css.
SYMBOLS = {*range(0x20, 0x100), *range(0x2000, 0x2800), *range(0x3000, 0x3020)}


def write(source: str, name: str, keep) -> None:
    options = subset.Options(flavor="woff2", layout_features=["*"])
    font = subset.load_font(source, options)
    subsetter = subset.Subsetter(options)
    subsetter.populate(unicodes=[code for code in font.getBestCmap() if keep(code)])
    subsetter.subset(font)
    subset.save_font(font, str(OUT / name), options)


if __name__ == "__main__":
    core = SYLLABLES | SYMBOLS
    write(sys.argv[1], "NotoSansKR-Medium-core.woff2", lambda code: code in core)
    write(sys.argv[1], "NotoSansKR-Medium-rest.woff2", lambda code: code not in core)
