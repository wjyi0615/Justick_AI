"""Government announcements about the site's crops, from the ministry's press release feed.

The feed carries every release with its full text, but only the newest ones, so each run merges
what it finds into policies.json. A release is kept when its title names a crop, when its title is
about produce in general and its text names a crop more than once, or when its title is about
supply or prices of produce as a whole (then `crops` is empty).
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import date, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from xml.etree import ElementTree

import httpx

from rebuild.crops import REGISTRY

MAFRA = "농림축산식품부"
MAFRA_FEED = "https://www.mafra.go.kr/bbs/home/792/rssList.do"  # Releases are KOGL type 1 (credit the source).
CONTENT = "{http://purl.org/rss/1.0/modules/content/}encoded"
KEEP = timedelta(days=365)
SUMMARY_LENGTH = 150

# One-syllable names occur inside other words (무 in 업무), so they must stand alone.
SEASONS = r"(?:(?:가을|겨울|봄|여름|월동|햇)\s?)?"
ALONE = r"(?:(?=$|[\s·,ㆍ‧、)\]])|(?:와|과|는|은|가|이|를|을|의|도)(?![가-힣]))"
# Names that also mean something else, or start in the middle of other words.
SPECIAL_NAMES = {"대파": r"(?<![가-힣])대파", "사과": r"사과(?!드|했|하|문)(?=[·,ㆍ‧、]|\s?(?:생산|재배|농가|가격|수급|출하|열과))"}
NOT_CROPS = ("배추김치",)
PRODUCE = re.compile(r"농산물|농축산물|채소|수급|가격|물가|할인|할당관세|재해|우박|한파|폭염|호우")
MARKET = re.compile(r"수급|가격안정|할인|할당관세|소비자물가")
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


def parse_feed(xml: str, ministry: str) -> list[dict]:
    policies = []
    for item in ElementTree.fromstring(xml).iter("item"):
        title = " ".join(item.findtext("title").split())
        text = " ".join(item.findtext(CONTENT, "").split())
        crops = related_crops(title, text)
        if crops is not None:
            policies.append({"date": parsedate_to_datetime(item.findtext("pubDate").strip()).date().isoformat(),
                             "title": title, "summary": summarize(text), "ministry": ministry,
                             "url": item.findtext("link").strip(), "crops": crops})
    return policies


def merge(stored: list[dict], found: list[dict], today: date) -> list[dict]:
    """Newest first. A release edited later keeps its first date; one posted twice is kept once."""
    first_dates = {policy["url"]: policy["date"] for policy in stored}
    found = [{**policy, "date": first_dates.get(policy["url"], policy["date"])} for policy in found]
    seen, merged = set(), []
    for policy in sorted([*found, *stored], key=lambda p: p["date"], reverse=True):
        keys = {policy["url"], re.sub(r"\W", "", policy["title"])}
        if seen.isdisjoint(keys) and policy["date"] >= (today - KEEP).isoformat():
            merged.append(policy)
        seen |= keys
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="policies.json to update")
    parser.add_argument("--rows", type=int, default=300, help="Newest releases to read (300: about ten weeks)")
    args = parser.parse_args()
    response = httpx.get(MAFRA_FEED, params={"row": args.rows}, timeout=30, follow_redirects=True)
    response.raise_for_status()
    stored = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else []
    policies = merge(stored, parse_feed(response.text, MAFRA), date.today())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(policies, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(policies)} announcements in {args.out}, newest {policies[0]['date'] if policies else 'none'}")


if __name__ == "__main__":
    main()
