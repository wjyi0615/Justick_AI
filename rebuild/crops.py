"""The one list of crops: what is fetched, what is trained, and how the site names them.

Adding a crop is one entry here plus an icon at app/frontend/public/icons/{name}컬.png.
Order is the order the site shows them in.
"""
from __future__ import annotations

from dataclasses import dataclass

BOTH = ("HIGH", "SPECIAL")
SPECIAL = ("SPECIAL",)


@dataclass(frozen=True)
class Crop:
    key: str        # file and URL name: {key}_separated.csv, /api/series/{key}/...
    name: str       # Korean name on the site; also the icon file name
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
    Crop("sweetpotato", "고구마", "05", "02", 10),
    Crop("onion", "양파", "12", "01", 1),
    Crop("cabbage", "배추", "10", "01", 10),
    Crop("potato", "감자", "05", "01", 20),
    Crop("radish", "무", "11", "01", 20),
    Crop("tomato", "토마토", "08", "03", 5),
    # Chosen from the Garak item survey (item-survey.yml, 2025-12-30..2026-12-15): traded on
    # every sampled day, one package size for 95%+ of volume. Fetched before they are trained.
    Crop("greenonion", "대파", "12", "02", 10, SPECIAL, trained=False),
    Crop("headcabbage", "양배추", "10", "04", 8, SPECIAL, trained=False),
    Crop("pepper", "풋고추", "12", "05", 10, BOTH, trained=False),
    Crop("lettuce", "상추", "10", "05", 4, SPECIAL, trained=False),
)

BY_KEY = {crop.key: crop for crop in REGISTRY}
TRAINED = tuple(crop.key for crop in REGISTRY if crop.trained)


def trained_series(crops=TRAINED, grades=BOTH) -> list[tuple[str, str]]:
    """(crop, grade) pairs to train, in site order, limited to each crop's own grades."""
    return [(crop.key, grade) for crop in REGISTRY if crop.key in crops
            for grade in crop.grades if grade in grades]
