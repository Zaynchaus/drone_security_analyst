from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Tuple

SEVERITIES = ["info", "low", "medium", "high", "critical"]


def sev_rank(sev: str) -> int:
    return SEVERITIES.index(sev)


def hhmm(ts: datetime) -> str:
    return ts.strftime("%H:%M")


@dataclass
class Telemetry:
    ts: datetime
    location: str = "drone dock"
    altitude_m: float = 0.0
    battery_pct: float = 100.0
    speed_ms: float = 0.0
    wind_ms: float = 0.0
    status: str = "ok"  # ok | returning | charging | gps_lost | link_lost


@dataclass
class FrameInput:
    ts: datetime
    description: str
    frame_id: Optional[int] = None
    location: Optional[str] = None


@dataclass
class Detection:
    obj_type: str  # vehicle | person | animal | object | hazard | structure
    subtype: str
    zone: str
    activity: str = "present"
    color: Optional[str] = None
    make_model: Optional[str] = None
    plate: Optional[str] = None
    attributes: Tuple[str, ...] = ()  # clothing etc., used for identity matching
    items: Tuple[str, ...] = ()  # carried items (crowbar, ...), used for rules
    role: Optional[str] = None  # guard | staff | delivery
    count: int = 1
    label: str = ""
    raw: str = ""
    entity_id: Optional[str] = None


@dataclass
class Alert:
    ts: datetime
    rule_id: str
    severity: str
    message: str
    zone: str
    reason: str = ""
    recommendation: str = ""
    entity_id: Optional[str] = None
    frame_id: Optional[int] = None
    alert_id: Optional[int] = None


def make_label(obj_type, subtype, color=None, make_model=None, role=None, count=1, attributes=()) -> str:
    if obj_type == "vehicle":
        core = make_model or ("SUV" if subtype == "suv" else subtype)
        s = f"{color} {core}" if color else core
    elif obj_type == "person":
        if count > 1:
            s = f"group of {count} people"
        else:
            s = {"guard": "security guard", "staff": "staff member", "delivery": "delivery courier"}.get(role, "person")
        if attributes:
            s += " (" + ", ".join(attributes) + ")"
    else:
        s = subtype
    return s[0].upper() + s[1:]
