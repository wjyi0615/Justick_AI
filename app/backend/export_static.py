"""Write the API responses the frontend reads as static JSON files for GitHub Pages."""
import argparse
import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.backend.api import create_app
from app.backend.item_pages import write_item_pages
from rebuild.crops import BOTH, trained_series

SERIES_QUERIES = ("period=daily&limit=2", "period=daily&limit=30",
                  "period=weekly&limit=26", "period=monthly&limit=24")


def frontend_urls() -> list[str]:
    urls = ["/api/catalog", "/api/policies", *(f"/api/home/{grade}" for grade in BOTH)]
    for crop, grade in trained_series():
        base = f"{crop}/{grade}"
        urls += [f"/api/series/{base}?{q}" for q in SERIES_QUERIES]
        urls += [f"/api/forecast/{base}", f"/api/runs/{base}", f"/api/history/{base}",
                 f"/api/performance/{base}", f"/api/usual/{base}"]
    return urls


def static_path(url: str) -> str:
    """Must match staticUrl in app/frontend/src/lib/api.js."""
    return url[1:].replace("?", "/").replace("=", "-").replace("&", "_") + ".json"


def export(db_path: Path, out_dir: Path) -> int:
    written = 0
    with TestClient(create_app(db_path)) as client:
        for url in frontend_urls():
            response = client.get(url)
            if response.status_code == 404:
                continue
            response.raise_for_status()
            target = out_dir / static_path(url)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(response.json(), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            written += 1
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Built site directory, e.g. app/frontend/dist")
    args = parser.parse_args()
    print(f"Wrote {export(args.db, args.out)} JSON files")

    def load(url: str):
        return json.loads((args.out / static_path(url)).read_text(encoding="utf-8"))

    print(f"Wrote {write_item_pages(load('/api/catalog'), args.out, load)} item pages")


if __name__ == "__main__":
    main()
