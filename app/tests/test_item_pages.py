import re
from pathlib import Path
from xml.etree import ElementTree

import pytest

from app.backend.item_pages import write_item_pages

INDEX = (Path(__file__).parents[1] / "frontend/index.html").read_text(encoding="utf-8")
CATALOG = [{"key": "lettuce", "name": "상추", "grades": [{"grade": "SPECIAL", "as_of": "2026-12-25"}]},
           {"key": "onion", "name": "양파", "grades": [{"grade": "HIGH", "as_of": "2026-12-24"},
                                                     {"grade": "SPECIAL", "as_of": "2026-12-25"}]}]


def test_each_published_series_gets_its_own_page(tmp_path):
    (tmp_path / "index.html").write_text(INDEX, encoding="utf-8")
    assert write_item_pages(CATALOG, tmp_path) == 3
    assert not (tmp_path / "detail/lettuce/high.html").exists()
    page = (tmp_path / "detail/lettuce/special.html").read_text(encoding="utf-8")
    assert "<title>상추(특) 도매가 · 딱대</title>" in page
    assert 'og:url" content="https://wjyi0615.github.io/Justick_AI/detail/lettuce/special"' in page
    # Only the text about the page changes: the same app loads.
    assert re.findall("<script.*?</script>", page) == re.findall("<script.*?</script>", INDEX)
    assert (tmp_path / "index.html").read_text(encoding="utf-8") == INDEX


def test_sitemap_lists_the_home_page_and_every_item_page(tmp_path):
    (tmp_path / "index.html").write_text(INDEX, encoding="utf-8")
    write_item_pages(CATALOG, tmp_path)
    ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    home = "https://wjyi0615.github.io/Justick_AI/"
    urls = ElementTree.parse(tmp_path / "sitemap.xml").findall("s:url", ns)
    assert [(u.find("s:loc", ns).text, u.find("s:lastmod", ns).text) for u in urls] == [
        (home, "2026-12-25"), (home + "detail/lettuce/special", "2026-12-25"),
        (home + "detail/onion/high", "2026-12-24"), (home + "detail/onion/special", "2026-12-25")]


def test_a_changed_index_fails_instead_of_publishing_the_wrong_title(tmp_path):
    (tmp_path / "index.html").write_text(INDEX.replace("og:title", "og:name"), encoding="utf-8")
    with pytest.raises(ValueError, match="og:title"):
        write_item_pages(CATALOG, tmp_path)
