"""Government announcements about the site's crops, from the press releases of two ministries.

The Ministry of Agriculture's feed carries only its newest releases, so each run merges what it
finds into policies.json; the Ministry of Finance and Economy adds price and tariff policy. A release is kept when its title names a crop, when its title is
about produce in general and its text names a crop more than once, or when its title is about
supply or prices of produce as a whole (then `crops` is empty).
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
from collections import Counter
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from xml.etree import ElementTree

import httpx

from rebuild.crops import REGISTRY

MAFRA = "농림축산식품부"
MAFRA_FEED = "https://www.mafra.go.kr/bbs/home/792/rssList.do"  # Releases are KOGL type 1 (credit the source).
MOFE = "재정경제부"
MOFE_API = "https://apis.data.go.kr/1053000/brief/list"  # KOGL type 1
MOFE_PAGE = ("https://mofe.go.kr/nw/nes/detailNesDtaView.do?searchBbsId1=MOSFBBS_000000000028"
             "&searchNttId1=MOSF_{:015d}&menuNo=4010100")
MOFE_DAYS = timedelta(days=90)
# Titles arrive with unescaped quotes, so the response is not valid JSON (2026-12-27).
MOFE_ITEM = re.compile(r'"itemId"\s*:\s*"(\d+)",\s*"registDate"\s*:\s*"([\d/]+)[^"]*".*?'
                       r'"title"\s*:\s*"(.*?)",\s*"contents"\s*:\s*"(.*?)"\s*(?:,\s*"files"|\})', re.S)
CONTENT = "{http://purl.org/rss/1.0/modules/content/}encoded"
KEEP = timedelta(days=365)
REPOST = timedelta(days=14)  # the same title again within this time is the same announcement
SUMMARY_LENGTH = 150

# One-syllable names occur inside other words (무 in 업무), so they must stand alone.
SEASONS = r"(?:(?:가을|겨울|봄|여름|월동|햇)\s?)?"
ALONE = r"(?:(?=$|[\s·,ㆍ‧、)\]])|(?:와|과|는|은|가|이|를|을|의|도)(?![가-힣]))"
# Names that also mean something else, or start in the middle of other words.
SPECIAL_NAMES = {"대파": r"(?<![가-힣])대파", "사과": r"사과(?!드|했|하|문)(?=[·,ㆍ‧、]|\s?(?:생산|재배|농가|가격|수급|출하|열과))"}
NOT_CROPS = ("배추김치",)
PRODUCE = re.compile(r"농산물|농축산물|채소|수급|가격|물가|할인|할당관세|재해|우박|한파|폭염|호우")
MARKET = re.compile(r"수급|가격안정|할인|할당관세|소비자물가|물가관계")
OTHER = re.compile(r"쌀|벼|한우|한돈|돼지|계란|(?<!농)축산|(?<!농축)수산|포도|사과|감귤")


def crop_pattern(names: dict[str, str]) -> re.Pattern:
    """One pattern for all crops, longest name first, so 양배추 is never also counted as 배추
    however many crops are added. `names`: crop key to Korean name."""
    def word(name: str) -> str:
        if name in SPECIAL_NAMES:
            return SPECIAL_NAMES[name]
        return rf"(?<![가-힣]){SEASONS}{name}{ALONE}" if len(name) == 1 else name

    longest_first = sorted(names.items(), key=lambda item: -len(item[1]))
    return re.compile("|".join([*NOT_CROPS, *(f"(?P<{key}>{word(name)})" for key, name in longest_first)]))


NAMES = {crop.key: crop.name for crop in REGISTRY}
CROPS = crop_pattern(NAMES)


def mentions(text: str, pattern: re.Pattern = CROPS) -> Counter:
    return Counter(match.lastgroup for match in pattern.finditer(text) if match.lastgroup)


def related_crops(title: str, text: str) -> list[str] | None:
    """Crop keys in site order; empty for produce as a whole; None when the site has no use for it."""
    named = set(mentions(title))
    if named or PRODUCE.search(title):
        named |= {key for key, count in mentions(text).items() if count > 1}
    if named:
        return [key for key in NAMES if key in named]
    return [] if MARKET.search(title) and not OTHER.search(title) else None


def summarize(text: str) -> str:
    """The release's opening sentence without the notes in brackets."""
    opening = re.sub(r"\s*\([^()]*\)|\*", "", text)
    sentence = re.match(r".*?다\.(?=\s|$)", opening)
    opening = (sentence[0] if sentence else opening).strip()
    if len(opening) <= SUMMARY_LENGTH:
        return opening
    return opening[:SUMMARY_LENGTH].rsplit(" ", 1)[0].rstrip(",") + "…"


def announcement(day: date, title: str, text: str, ministry: str, url: str) -> dict | None:
    title, text = " ".join(title.split()), " ".join(text.split())
    crops = related_crops(title, text)
    if crops is None:
        return None
    return {"date": day.isoformat(), "title": title, "summary": summarize(text), "ministry": ministry,
            "url": url, "crops": crops}


def parse_mafra(xml: str) -> list[dict]:
    found = [announcement(parsedate_to_datetime(item.findtext("pubDate").strip()).date(), item.findtext("title"),
                          item.findtext(CONTENT, ""), MAFRA, item.findtext("link").strip())
             for item in ElementTree.fromstring(xml).iter("item")]
    return [policy for policy in found if policy]


def parse_mofe(body: str) -> list[dict]:
    """Replies to news reports, titled (보도설명), are left out."""
    items = MOFE_ITEM.findall(body)
    expected = body.count('"itemId"')
    if '"totalCnt"' not in body or len(items) != expected:
        raise ValueError(f"MOFE response not understood: {len(items)} of {expected} items read")
    plain = lambda markup: html.unescape(re.sub(r"<[^>]+>", " ", markup.replace('\\"', '"').replace("\\n", " ")))
    found = [announcement(datetime.strptime(day, "%m/%d/%Y").date(), plain(title), plain(text), MOFE,
                          MOFE_PAGE.format(int(number)))
             for number, day, title, text in items if "보도설명" not in title]
    return [policy for policy in found if policy]


def fetch_mafra(rows: int) -> list[dict]:
    response = httpx.get(MAFRA_FEED, params={"row": rows}, timeout=30, follow_redirects=True)
    response.raise_for_status()
    return parse_mafra(response.text)


def fetch_mofe(key: str, today: date) -> list[dict]:
    response = httpx.get(MOFE_API, timeout=60, params={
        "serviceKey": key, "start_date": f"{today - MOFE_DAYS:%Y%m%d}", "end_date": f"{today:%Y%m%d}",
        "page_no": 1, "page_unit": 1000, "result_type": "json"})
    response.raise_for_status()
    return parse_mofe(response.text)


def merge(stored: list[dict], found: list[dict], today: date) -> list[dict]:
    """Newest first. A release edited later keeps its first date; one posted twice, or by both
    ministries, is kept once. Monthly meetings share a title, so only a repeat within REPOST counts."""
    first_dates = {policy["url"]: policy["date"] for policy in stored}
    found = [{**policy, "date": first_dates.get(policy["url"], policy["date"])} for policy in found]
    urls, titles, merged = set(), {}, []
    for policy in sorted([*found, *stored], key=lambda p: p["date"], reverse=True):
        day, title = date.fromisoformat(policy["date"]), re.sub(r"\W", "", policy["title"])
        repeated = policy["url"] in urls or (title in titles and titles[title] - day <= REPOST)
        if not repeated and day >= today - KEEP:
            merged.append(policy)
        urls.add(policy["url"])
        titles[title] = day
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="policies.json to update")
    parser.add_argument("--rows", type=int, default=300, help="Newest releases to read (300: about ten weeks)")
    args = parser.parse_args()
    today, key = date.today(), os.environ.get("MOFE_API_KEY")
    sources = {MAFRA: lambda: fetch_mafra(args.rows)}
    if key:
        sources[MOFE] = lambda: fetch_mofe(key, today)
    found = []
    for ministry, fetch in sources.items():
        try:
            found += fetch()
        except (httpx.HTTPError, ValueError, ElementTree.ParseError) as error:
            # The message of an HTTP error holds the address, and with it the key.
            print(f"::warning::{ministry} announcements not fetched: {type(error).__name__}")
    stored = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else []
    policies = merge(stored, found, today)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(policies, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(policies)} announcements in {args.out}, newest {policies[0]['date'] if policies else 'none'}")


if __name__ == "__main__":
    main()
