from datetime import date

import pytest
from fastapi.testclient import TestClient

from app.backend.api import create_app
<<<<<<< HEAD
from app.ingest.policy import NAMES, crop_pattern, mentions, merge, parse_feed, related_crops, summarize
=======
from app.ingest.policy import NAMES, crop_pattern, mentions, merge, parse_mafra, parse_mofe, related_crops, summarize
>>>>>>> feat/mofe-policies

FEED = """<?xml version="1.0" encoding="UTF-8"?>
<rss xmlns:content="http://purl.org/rss/1.0/modules/content/" version="2.0"><channel><title>RSS</title>
<item><title>생산자·소비자와 함께  겨울철 채소류 수급안정 방안 논의</title>
<link>https://www.mafra.go.kr/bbs/home/792/582667/artclView.do</link>
<content:encoded><![CDATA[  농림축산식품부(장관 송미령, 이하 ‘농식품부’)는 12월 18일(금) 위원회를 개최하였다. 겨울철 배추·무 수급을 점검했다.
배추는 추가로 비축하고 무는 생육을 관리한다. 양파도 살핀다. ]]></content:encoded>
<pubDate>Mon, 21 Dec 2026 09:00:00 +0900</pubDate></item>
<item><title>구제역이 추가 확인되어 방역관리 강화</title><link>https://www.mafra.go.kr/x</link>
<content:encoded><![CDATA[ 업무를 강화한다. ]]></content:encoded><pubDate>Sat, 26 Dec 2026 14:44:36 +0900</pubDate></item>
</channel></rss>"""


# Real titles from the ministry's feed, October to December 2026.
@pytest.mark.parametrize("title, text, expected", [
    ("가을배추·무 풍작, 올해 김장은 부담 없이 ‘한 포기 더’ 담그세요!", "대파, 양파 양파", ["cabbage", "radish", "onion"]),
    ("농식품부, 폭염·호우 등 피해농가에 재해복구비 지원", "양파 양배추 양파 양배추 배추", ["headcabbage", "onion"]),
    ("산업 경쟁력 강화 및 민생 안정을 위해 내년도 할당관세 추진", "", []),
    ("2026년 쌀 수급안정대책 마련", "벼 재배면적", None),
    ("자동차·가전부터 한우·수산물까지...최대 50% 할인 정부", "배추 무", None),
    ("2027년 농작물 준보험 신규 도입 및 보험 확대", "감자 감자", None),
    ("농관원, 배추김치 원산지 표시 단속", "배추김치 배추김치", None),
    ("담당 실무자 업무와 의무, 무상 무역", "", None)])
def test_only_announcements_about_the_sites_crops_are_kept(title, text, expected):
    assert related_crops(title, text) == expected


def test_a_feed_item_becomes_an_announcement():
<<<<<<< HEAD
    assert parse_feed(FEED, "농림축산식품부") == [{
=======
    assert parse_mafra(FEED) == [{
>>>>>>> feat/mofe-policies
        "date": "2026-12-21", "title": "생산자·소비자와 함께 겨울철 채소류 수급안정 방안 논의",
        "summary": "농림축산식품부는 12월 18일 위원회를 개최하였다.", "ministry": "농림축산식품부",
        "url": "https://www.mafra.go.kr/bbs/home/792/582667/artclView.do", "crops": ["cabbage", "radish"]}]


def test_a_long_opening_is_cut_between_words():
    text = summarize("배추를 추가로 비축하고 " * 20)
    assert len(text) <= 151 and text.endswith(" 배추를…")


def test_merging_keeps_old_ones_first_dates_and_one_copy_of_a_repost():
    policy = lambda url, day, title: {"url": url, "date": day, "title": title}
    stored = [policy("a", "2026-12-01", "배추 대책"), policy("old", "2025-12-01", "지난해 대책")]
    found = [policy("a", "2026-12-20", "배추 대책(수정)"), policy("b", "2026-12-10", "무 대책"),
             policy("c", "2026-12-09", "‘무’ 대책")]
    assert [(p["url"], p["date"]) for p in merge(stored, found, date(2026, 12, 27))] == [
        ("b", "2026-12-10"), ("a", "2026-12-01")]


def test_the_api_has_no_announcements_until_some_are_collected(tmp_path):
    with TestClient(create_app(tmp_path / "justick.db")) as client:
        assert client.get("/api/policies").json() == []
        (tmp_path / "policies.json").write_text('[{"title": "배추 대책"}]', encoding="utf-8")
        assert client.get("/api/policies").json() == [{"title": "배추 대책"}]


# Crops the site may add later whose names overlap with today's or with everyday words.
MORE = {name: name for name in ("배", "감", "파", "쪽파", "고추", "애호박", "호박", "사과")}


@pytest.mark.parametrize("text, expected", [
    ("배추 수급안정 대책", {"배추"}), ("감자·감귤 가격", {"감자"}), ("물가 파급 효과", set()), ("풋고추 할인", {"풋고추"}),
    ("쪽파와 대파", {"쪽파", "대파"}), ("애호박과 호박", {"애호박", "호박"}), ("장관, 늑장 대응 사과", set()),
    ("사과·배 총 생산량", {"사과", "배"}), ("양배추, 배추", {"양배추", "배추"})])
def test_adding_crops_does_not_mix_up_their_names(text, expected):
    names = {f"c{i}": name for i, name in enumerate([*NAMES.values(), *MORE])}
    assert {names[key] for key in mentions(text, crop_pattern(names))} == expected
<<<<<<< HEAD
=======


# As the API answers: quotes inside the title are not escaped.
MOFE = """{ "result" : { "items" : [
 { "itemId" : "0000080113", "registDate" : "12/02/2026 00:00:00", "divisionName" : "민생경제국", "deptName" : "물가정책과",
   "writerName" : "권기민", "groupCode" : "brief", "title" : "「"먹거리" 물가관계차관회의」 개최",
   "contents" : "<p style=\\"x: &quot;y&quot;\\">차관은 12.2( 수 ) 회의를 주재하였습니다. ※ 자세한 내용은 첨부</p>",
   "files" : [ { "fileName" : "a.pdf", "fileUrl" : "https://www.mofe.go.kr/a" } ] },
 { "itemId" : "0000080159", "registDate" : "12/07/2026 00:00:00", "divisionName" : "", "deptName" : "", "writerName" : "",
   "groupCode" : "brief", "title" : "2026년 12월 물가연동국고채 종목별 연동계수", "contents" : "<p>연동계수입니다.</p>", "files" : [] }
 ] }, "pageNo" : "1", "pageUnit" : "1000", "resultCode" : "00", "resultMsg" : "", "totalCnt" : "2" }"""


def test_finance_ministry_releases_are_read_despite_the_broken_json():
    assert parse_mofe(MOFE) == [{
        "date": "2026-12-02", "title": "「\"먹거리\" 물가관계차관회의」 개최", "summary": "차관은 12.2 회의를 주재하였습니다.",
        "ministry": "재정경제부", "crops": [], "url": "https://mofe.go.kr/nw/nes/detailNesDtaView.do?"
        "searchBbsId1=MOSFBBS_000000000028&searchNttId1=MOSF_000000000080113&menuNo=4010100"}]


@pytest.mark.parametrize("body", ['{"resultCode": "Fail"}', MOFE.replace('"contents"', '"text"', 1)])
def test_an_unreadable_answer_is_an_error_not_an_empty_list(body):
    with pytest.raises(ValueError, match="not understood"):
        parse_mofe(body)


def test_a_monthly_meeting_is_not_taken_for_a_repost():
    meeting = lambda url, day: {"url": url, "date": day, "title": "물가관계차관회의 개최"}
    found = [meeting("dec", "2026-12-02"), meeting("nov", "2026-11-03"), meeting("nov-again", "2026-11-02")]
    assert [p["url"] for p in merge([], found, date(2026, 12, 27))] == ["dec", "nov"]
>>>>>>> feat/mofe-policies
