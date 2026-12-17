"""The one list of crops: what is fetched, what is trained, and how the site names them.

Adding a crop is one entry here plus an icon at app/frontend/public/icons/{name}컬.png.
Order is the order the site shows them in, grouped as on the main page.
"""
from __future__ import annotations

from dataclasses import dataclass

BOTH = ("HIGH", "SPECIAL")
SPECIAL = ("SPECIAL",)


@dataclass(frozen=True)
class Crop:
    key: str        # file and URL name: {key}_separated.csv, /api/series/{key}/...
    name: str       # Korean name on the site; also the icon file name
    group: str      # the site's filter on the main page
    large: str      # katSale large category code
    medium: str     # katSale medium category code
    unit_kg: int    # package size prices are quoted for
    # Grades to train (특 = SPECIAL, 상 = HIGH). The site shows those that got published, so a
    # grade too thin to evaluate (onion 상 at Garak, under 1% of volume) drops out by itself.
    grades: tuple[str, ...] = BOTH
    trained: bool = True            # False: fetched into market-data only, not trained or shown

    @property
    def unit(self) -> str:
        return f"{self.unit_kg}kg"


REGISTRY: tuple[Crop, ...] = (
    # 대파, 양배추, 풋고추 and 상추 were chosen from the Garak item survey (item-survey.yml,
    # 2025-12-30..2026-12-15): traded on every sampled day, one package size for 95%+ of
    # volume. 상 is 27% of pepper volume and under 1% of the other three's.
    Crop("cabbage", "배추", "잎채소", "10", "01", 10),
    Crop("headcabbage", "양배추", "잎채소", "10", "04", 8, SPECIAL),
    Crop("lettuce", "상추", "잎채소", "10", "05", 4, SPECIAL),
    Crop("greenonion", "대파", "잎채소", "12", "02", 10, SPECIAL),
    Crop("radish", "무", "뿌리채소", "11", "01", 20),
    Crop("potato", "감자", "뿌리채소", "05", "01", 20),
    Crop("sweetpotato", "고구마", "뿌리채소", "05", "02", 10),
    Crop("onion", "양파", "뿌리채소", "12", "01", 1),
    Crop("tomato", "토마토", "열매채소", "08", "03", 5),
    Crop("pepper", "풋고추", "열매채소", "12", "05", 10),
)

BY_KEY = {crop.key: crop for crop in REGISTRY}
TRAINED = tuple(crop.key for crop in REGISTRY if crop.trained)


def trained_series(crops=TRAINED, grades=BOTH) -> list[tuple[str, str]]:
    """(crop, grade) pairs to train, in site order, limited to each crop's own grades."""
    return [(crop.key, grade) for crop in REGISTRY if crop.key in crops
            for grade in crop.grades if grade in grades]
