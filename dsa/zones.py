"""The monitored property: named zones, their risk class and map coordinates."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class Zone:
    name: str
    x: float
    y: float
    restricted: bool = False
    entry_point: bool = False
    aliases: Tuple[str, ...] = ()


ZONES = {
    z.name: z
    for z in [
        Zone("main gate", 8, 50, entry_point=True, aliases=("main gate", "front gate", "entrance gate", "gate")),
        Zone("parking lot", 30, 80, aliases=("parking lot", "car park", "parking")),
        Zone("garage", 62, 84, aliases=("garage",)),
        Zone("loading dock", 92, 58, aliases=("loading dock", "loading bay", "unloading bay")),
        Zone("warehouse entrance", 78, 32, aliases=("warehouse entrance", "warehouse door", "warehouse")),
        Zone("back door", 56, 10, restricted=True, aliases=("back door", "rear door", "rear entrance")),
        Zone("perimeter fence", 12, 12, restricted=True, aliases=("perimeter fence", "fence line", "perimeter", "fence")),
        Zone("rooftop", 40, 30, restricted=True, aliases=("rooftop", "roof")),
        Zone("drone dock", 50, 54, aliases=("drone dock", "dock station", "charging station")),
    ]
}

_ALIAS = {a: z.name for z in ZONES.values() for a in z.aliases}
_ZONE_RE = re.compile(r"\b(" + "|".join(re.escape(a) for a in sorted(_ALIAS, key=len, reverse=True)) + r")\b")


def find_zones(text: str) -> List[Tuple[int, int, str]]:
    return [(m.start(), m.end(), _ALIAS[m.group(1)]) for m in _ZONE_RE.finditer(text.lower())]


def resolve_zone(text: str, default: Optional[str] = None) -> Optional[str]:
    """First zone named in text; an origin ("from the garage to the gate") is skipped in favour of the destination."""
    t = text.lower()
    zs = find_zones(t)
    if not zs:
        return default

    def is_origin(i: int) -> bool:
        s, e, _ = zs[i]
        if not re.search(r"\bfrom\s+(?:the\s+)?$", t[max(0, s - 12): s]):
            return False
        return any(re.search(r"\b(to|towards?|into)\b", t[e:zs[j][0]]) for j in range(i + 1, len(zs)))

    dest = [zs[i] for i in range(len(zs)) if not is_origin(i)]
    return (dest or zs)[0][2]


def strip_zones(text: str) -> str:
    """Blank out zone words so e.g. 'car park' or 'loading dock' are not read as objects/activities."""
    t = text.lower()
    for s, e, _ in reversed(find_zones(t)):
        t = t[:s] + " " + t[e:]
    return t


def is_restricted(zone: str) -> bool:
    z = ZONES.get(zone)
    return bool(z and z.restricted)
