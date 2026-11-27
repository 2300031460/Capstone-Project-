"""Central configuration: paths, data sources, and the competition splits.

The competition groups below define the experimental design. All four men's
leagues are from the SAME season (2015/16), which controls for era effects
when measuring cross-league transfer -- the confound that makes most published
transfer comparisons hard to interpret.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

for _d in (RAW, PROCESSED, MODELS, REPORTS, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

SB_BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"

# (competition_id, season_id, label)
BIG4_2015_16 = [
    (11, 27, "La Liga 2015/16"),
    (2, 27, "Premier League 2015/16"),
    (12, 27, "Serie A 2015/16"),
    (7, 27, "Ligue 1 2015/16"),
]

INTERNATIONAL = [
    (43, 3, "World Cup 2018"),
    (43, 106, "World Cup 2022"),
    (55, 43, "Euro 2020"),
    (55, 282, "Euro 2024"),
    (223, 282, "Copa America 2024"),
    (1267, 107, "AFCON 2023"),
]

WOMENS = [
    (182, 281, "Liga F 2023/24"),
    (49, 107, "NWSL 2023"),
    (37, 281, "FA WSL 2023/24"),
    (135, 281, "Frauen Bundesliga 2023/24"),
    (131, 281, "Serie A Women 2023/24"),
    (72, 107, "Women's World Cup 2023"),
    (72, 30, "Women's World Cup 2019"),
    (37, 90, "FA WSL 2020/21"),
    (37, 4, "FA WSL 2018/19"),
    (37, 42, "FA WSL 2019/20"),
    (53, 106, "UEFA Women's Euro 2022"),
    (53, 315, "UEFA Women's Euro 2025"),
]

ALL_COMPETITIONS = BIG4_2015_16 + INTERNATIONAL + WOMENS

# Pitch geometry, StatsBomb coordinate system (120 x 80), attacking right.
PITCH_LENGTH = 120.0
PITCH_WIDTH = 80.0
GOAL_Y = 40.0
GOAL_HALF_WIDTH = 3.66  # 7.32 m goal, StatsBomb units are yards-ish but goal spans 36->44
GOAL_CENTRE = (120.0, 40.0)
POST_LEFT = (120.0, 36.0)
POST_RIGHT = (120.0, 44.0)

# Penalties are a fixed, well-known conversion problem and are modelled
# separately rather than allowed to dominate the high-xG region.
PENALTY_XG = 0.76

RANDOM_STATE = 42
