"""A page file per crop and grade, and a sitemap, for GitHub Pages.

Pages has no routing: a detail address without its own file is answered with 404.html, which
looks right but is a 404 to search engines and link previews.
"""
import re
from html import escape
from pathlib import Path

GRADE_NAMES = {"HIGH": "상", "SPECIAL": "특"}


def _set(html: str, pattern: str, value: str) -> str:
    html, count = re.subn(pattern, lambda match: match[1] + escape(value) + match[2], html)
    if count != 1:
        raise ValueError(f"index.html: {count} matches for {pattern}")
    return html


def item_page(index: str, url: str, name: str) -> str:
    """The built index.html with this item's title, description and address. No prices: link
    previews are cached, so a price would stay on show long after it changed."""
    title = f"{name} 도매가 · 딱대"  # Must match itemTitle in app/frontend/src/lib/api.js.
    text = f"가락시장 {name} 도매가가 평소보다 비싼지 싼지, 해마다 이맘때 가격과 비교해 보세요. 매일 갱신해요."
    for pattern, value in ((r"(<title>)[^<]*(</title>)", title),
                           (r'(<meta property="og:title" content=")[^"]*(")', title),
                           (r'(<meta name="description" content=")[^"]*(")', text),
                           (r'(<meta property="og:description" content=")[^"]*(")', text),
                           (r'(<meta property="og:url" content=")[^"]*(")', url)):
        index = _set(index, pattern, value)
    return index


def write_item_pages(catalog: list[dict], site: Path) -> int:
    """`site`: the built site, whose index.html names the public address in og:url."""
    index = (site / "index.html").read_text(encoding="utf-8")
    home = re.search(r'<meta property="og:url" content="([^"]*)"', index)[1]
    entries = [(home, max(grade["as_of"] for item in catalog for grade in item["grades"]))]
    for item in catalog:
        for grade in item["grades"]:
            path = f"detail/{item['key']}/{grade['grade'].lower()}"
            target = site / f"{path}.html"  # Pages serves it at the address without .html
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(item_page(index, home + path, f"{item['name']}({GRADE_NAMES[grade['grade']]})"),
                              encoding="utf-8")
            entries.append((home + path, grade["as_of"]))
    (site / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "".join(f"<url><loc>{escape(url)}</loc><lastmod>{day}</lastmod></url>\n" for url, day in entries)
        + "</urlset>\n", encoding="utf-8")
    return len(entries) - 1
