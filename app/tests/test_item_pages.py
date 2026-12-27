import re
from pathlib import Path
from xml.etree import ElementTree

import pytest

from app.backend.item_pages import usual_text, write_item_pages

INDEX = (Path(__file__).parents[1] / "frontend/index.html").read_text(encoding="utf-8")
CATALOG = [{"key": "lettuce", "name": "상추", "unit": "4kg", "grades": [{"grade": "SPECIAL", "as_of": "2026-12-25"}]},
           {"key": "onion", "name": "양파", "unit": "1kg", "grades": [{"grade": "HIGH", "as_of": "2026-12-24"},
                                                                    {"grade": "SPECIAL", "as_of": "2026-12-25"}]}]

HISTORY = {"date": ["2026-12-24", "2026-12-25"], "price": [11000.0, 12345.0]}
USUAL = {"now": 12000.0, "usual": 8000.0, "season": [{"year": 2024, "price": 7000.5}, {"year": 2025, "price": 9000.0}]}


def load(url):
    if url == "/api/policies":
        return []
    return HISTORY if url.startswith("/api/history/") else USUAL


def test_each_published_series_gets_its_own_page(tmp_path):
    (tmp_path / "index.html").write_text(INDEX, encoding="utf-8")
    assert write_item_pages(CATALOG, tmp_path, load) == 3
    assert not (tmp_path / "detail/lettuce/high.html").exists()
    page = (tmp_path / "detail/lettuce/special.html").read_text(encoding="utf-8")
    assert "<title>상추(특) 도매가 · 딱대</title>" in page
    assert 'og:url" content="https://wjyi0615.github.io/Justick_AI/detail/lettuce/special"' in page
    # The same app loads.
    assert re.findall("<script.*?</script>", page) == re.findall("<script.*?</script>", INDEX)


def test_prices_are_readable_without_running_the_app(tmp_path):
    (tmp_path / "index.html").write_text(INDEX, encoding="utf-8")
    write_item_pages(CATALOG, tmp_path, load)
    page = (tmp_path / "detail/lettuce/special.html").read_text(encoding="utf-8")
    assert "2026-12-25 가락시장 상추(특) 도매가격은 4kg에 12,345원이에요." in page
    assert "중간값은 12,000원으로, 평소보다 50% 비싸요. 평소 이맘때 가격은 8,000원이에요." in page
    assert page.index("<td>2026-12-25</td>") < page.index("<td>2026-12-24</td>")
    assert "<td>2025년</td><td>9,000원</td>" in page
    assert "<td>2024년</td><td>7,001원</td>" in page  # rounded as in the app
    # Previews are cached, so the head carries no price.
    assert "원" not in page.split("</head>")[0]
    home = (tmp_path / "index.html").read_text(encoding="utf-8")
    link = '<a href="https://wjyi0615.github.io/Justick_AI/detail/onion/high">양파(상) 도매가</a> 1kg 12,345원'
    assert link in home and link in page


@pytest.mark.parametrize("now, usual, expected", [
    (1200, 1000, "평소와 비슷해요"), (700, 1000, "평소보다 30% 싸요"), (2500, 1000, "평소의 2.5배예요"), (1000, None, "")])
def test_usual_text_follows_the_app(now, usual, expected):
    text = usual_text({"now": now, "usual": usual})
    assert expected in text if expected else text == ""


def test_sitemap_lists_the_home_page_and_every_item_page(tmp_path):
    (tmp_path / "index.html").write_text(INDEX, encoding="utf-8")
    write_item_pages(CATALOG, tmp_path, load)
    ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    home = "https://wjyi0615.github.io/Justick_AI/"
    urls = ElementTree.parse(tmp_path / "sitemap.xml").findall("s:url", ns)
    assert [(u.find("s:loc", ns).text, u.find("s:lastmod", ns).text) for u in urls] == [
        (home, "2026-12-25"), (home + "detail/lettuce/special", "2026-12-25"),
        (home + "detail/onion/high", "2026-12-24"), (home + "detail/onion/special", "2026-12-25")]


def test_a_changed_index_fails_instead_of_publishing_the_wrong_title(tmp_path):
    (tmp_path / "index.html").write_text(INDEX.replace("og:title", "og:name"), encoding="utf-8")
    with pytest.raises(ValueError, match="og:title"):
        write_item_pages(CATALOG, tmp_path, load)


def test_a_changed_root_fails_instead_of_publishing_empty_pages(tmp_path):
    (tmp_path / "index.html").write_text(INDEX.replace('id="root"', 'id="app"'), encoding="utf-8")
    with pytest.raises(ValueError, match="root"):
        write_item_pages(CATALOG, tmp_path, load)


def test_policies_get_a_readable_page_and_a_sitemap_entry(tmp_path):
    policy = {"date": "2026-12-21", "title": "배추 <수급> 대책", "summary": "추가로 비축한다.", "ministry": "농림축산식품부",
              "url": "https://www.mafra.go.kr/1", "crops": ["cabbage"]}
    (tmp_path / "index.html").write_text(INDEX, encoding="utf-8")
    assert write_item_pages(CATALOG, tmp_path, lambda url: [policy] if url == "/api/policies" else load(url)) == 3
    page = (tmp_path / "policy.html").read_text(encoding="utf-8")
    assert "<title>농산물 정책 소식 · 딱대</title>" in page
    assert '<a href="https://www.mafra.go.kr/1">배추 &lt;수급&gt; 대책</a>' in page
    assert "Justick_AI/policy</loc><lastmod>2026-12-21<" in (tmp_path / "sitemap.xml").read_text(encoding="utf-8")
