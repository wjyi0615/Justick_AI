"""A page file per crop and grade, and a sitemap, for GitHub Pages.

Pages has no routing: a detail address without its own file is answered with 404.html, which
looks right but is a 404 to search engines and link previews. Each page also carries its prices
as plain HTML, for search engines that do not run the app; the app replaces them when it starts.
"""
import re
from collections.abc import Callable
from html import escape
from pathlib import Path

GRADE_NAMES = {"HIGH": "상", "SPECIAL": "특"}
ROOT = '<div id="root"></div>'
RECENT_DAYS = 7
PAST_YEARS = 8      # Must match PAST_YEARS in PriceSummary.jsx.
USUAL_GAP = 0.2     # Must match USUAL_GAP in app/frontend/src/lib/api.js.


def _set(html: str, pattern: str, value: str) -> str:
    html, count = re.subn(pattern, lambda match: match[1] + escape(value) + match[2], html)
    if count != 1:
        raise ValueError(f"index.html: {count} matches for {pattern}")
    return html


def _money(price: float) -> str:
    return f"{int(price + 0.5):,}원"  # Halves go up as in the app; format() would round them to even.


def _table(caption: str, first: str, rows: list[tuple[str, float]]) -> str:
    body = "".join(f"<tr><td>{label}</td><td>{_money(price)}</td></tr>" for label, price in rows)
    return (f"<table><caption>{caption}</caption><thead><tr><th>{first}</th><th>도매가격</th></tr></thead>"
            f"<tbody>{body}</tbody></table>")


def _with_content(html: str, content: str) -> str:
    if html.count(ROOT) != 1:
        raise ValueError(f"index.html: {html.count(ROOT)} matches for {ROOT}")
    return html.replace(ROOT, f'<div id="root"><main class="page-content static-page">{content}</main></div>')


def usual_text(report: dict) -> str:
    """Same wording and threshold as usualGap in app/frontend/src/lib/api.js."""
    if not report["usual"]:
        return ""
    ratio = report["now"] / report["usual"]
    if abs(ratio - 1) <= USUAL_GAP:
        gap = "평소와 비슷해요"
    elif ratio >= 2:
        gap = f"평소의 {ratio:.1f}배예요"
    else:
        gap = f"평소보다 {int(abs(ratio - 1) * 100 + 0.5)}% {'비싸요' if ratio > 1 else '싸요'}"
    return (f"<p>최근 5거래일의 중간값은 {_money(report['now'])}으로, {gap}. "
            f"평소 이맘때 가격은 {_money(report['usual'])}이에요.</p>")


def item_content(name: str, unit: str, history: dict, report: dict, links: str) -> str:
    days = list(zip(history["date"], history["price"]))[-RECENT_DAYS:]
    season = [(f"{row['year']}년", row["price"]) for row in report["season"][-PAST_YEARS:]]
    return (f"<h1>{name} 도매가</h1>"
            f"<p>{days[-1][0]} 가락시장 {name} 도매가격은 {unit}에 {_money(days[-1][1])}이에요.</p>"
            + usual_text(report) + _table(f"최근 거래일 가격 ({unit})", "날짜", days[::-1])
            + (_table(f"해마다 이맘때 가격 ({unit})", "연도", season[::-1]) if season else "") + links)


def policy_content(policies: list[dict]) -> str:
    listed = "".join(f'<li><h2><a href="{escape(p["url"])}">{escape(p["title"])}</a></h2>'
                     f'<p>{p["date"]} {escape(p["ministry"])}. {escape(p["summary"])}</p></li>' for p in policies)
    return f"<h1>농산물 정책 소식</h1><ul>{listed}</ul>"


def item_page(index: str, url: str, name: str) -> str:
    """No prices in the head: link previews are cached, so a price would stay on show long after it changed."""
    return _titled(index, url, f"{name} 도매가 · 딱대",  # Must match itemTitle in app/frontend/src/lib/api.js.
                   f"가락시장 {name} 도매가가 평소보다 비싼지 싼지, 해마다 이맘때 가격과 비교해 보세요. 매일 갱신해요.")


def _titled(index: str, url: str, title: str, text: str) -> str:
    """The built index.html with this page's title, description and address."""
    for pattern, value in ((r"(<title>)[^<]*(</title>)", title),
                           (r'(<meta property="og:title" content=")[^"]*(")', title),
                           (r'(<meta name="description" content=")[^"]*(")', text),
                           (r'(<meta property="og:description" content=")[^"]*(")', text),
                           (r'(<meta property="og:url" content=")[^"]*(")', url)):
        index = _set(index, pattern, value)
    return index


def write_item_pages(catalog: list[dict], site: Path, load: Callable[[str], dict]) -> int:
    """`site`: the built site, whose index.html names the public address in og:url.
    `load`: an exported API response by its URL."""
    index = (site / "index.html").read_text(encoding="utf-8")
    home = re.search(r'<meta property="og:url" content="([^"]*)"', index)[1]
    entries = [(home, max(grade["as_of"] for item in catalog for grade in item["grades"]))]
    pages, listed = [], []
    for item in catalog:
        for grade in item["grades"]:
            base = f"{item['key']}/{grade['grade']}"
            path, name = f"detail/{base.lower()}", f"{item['name']}({GRADE_NAMES[grade['grade']]})"
            history = load(f"/api/history/{base}")
            pages.append((path, name, item["unit"], history, load(f"/api/usual/{base}")))
            listed.append(f'<li><a href="{home}{path}">{name} 도매가</a> {item["unit"]} '
                          f'{_money(history["price"][-1])} ({history["date"][-1]})</li>')
            entries.append((home + path, grade["as_of"]))
    links = f"<h2>품목별 도매가</h2><ul>{''.join(listed)}</ul>"
    for path, name, unit, history, report in pages:
        target = site / f"{path}.html"  # Pages serves it at the address without .html
        target.parent.mkdir(parents=True, exist_ok=True)
        page = item_page(index, home + path, name)
        target.write_text(_with_content(page, item_content(name, unit, history, report, links)), encoding="utf-8")
    policies = load("/api/policies")
    if policies:
        page = _titled(index, home + "policy", "농산물 정책 소식 · 딱대",  # Must match PolicyPage.jsx.
                       "배추·무·양파 등 가락시장 품목과 관련된 정부 발표를 품목별로 모았어요.")
        (site / "policy.html").write_text(_with_content(page, policy_content(policies)), encoding="utf-8")
        entries.append((home + "policy", policies[0]["date"]))
    (site / "index.html").write_text(_with_content(index, f"<h1>가락시장 농산물 도매가</h1>{links}"), encoding="utf-8")
    (site / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "".join(f"<url><loc>{escape(url)}</loc><lastmod>{day}</lastmod></url>\n" for url, day in entries)
        + "</urlset>\n", encoding="utf-8")
    return len(pages)
