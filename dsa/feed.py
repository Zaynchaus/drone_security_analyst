"""Simulated drone feed. Telemetry and video frames arrive as two independent streams in a simple text format
that mirrors the assignment brief:

    Time 00:01, location: gate, altitude: 30, battery: 91, wind: 3, status: ok
    Frame 1: blue truck at gate               (takes the time of the last 'Time' line)
    Frame 2 @00:03: person in dark hoodie standing at main gate
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Union

from .models import FrameInput, Telemetry

BASE_DATE = date(2026, 12, 12)
SCEN_DIR = Path(__file__).parent / "scenarios"

_TIME = re.compile(r"^\s*time\s+(\d{1,2}):(\d{2})\s*[,;:]?\s*(.*)$", re.I)
_FRAME = re.compile(r"^\s*frame\s*(\d+)?\s*(?:[@(\[]\s*(\d{1,2}):(\d{2})\s*[)\]]?)?\s*[:\-]\s*(.+)$", re.I)
_KV = re.compile(r"([a-z_]+)\s*[:=]\s*([^,;]+)", re.I)
_KEYS = {"location": "location", "loc": "location", "zone": "location", "altitude": "altitude_m", "alt": "altitude_m",
         "altitude_m": "altitude_m", "battery": "battery_pct", "batt": "battery_pct", "battery_pct": "battery_pct",
         "wind": "wind_ms", "wind_ms": "wind_ms", "speed": "speed_ms", "speed_ms": "speed_ms", "status": "status"}

FeedItem = Union[Telemetry, FrameInput]


def _num(s: str) -> float:
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else 0.0


def parse_feed_text(text: str, base_date: date = BASE_DATE) -> List[FeedItem]:
    items: List[FeedItem] = []
    tel = Telemetry(ts=datetime.combine(base_date, datetime.min.time()))
    day, prev_min, cur_min = 0, None, 0

    def stamp(h: int, m: int) -> datetime:
        nonlocal day, prev_min
        mins = h * 60 + m
        if prev_min is not None and prev_min - mins > 12 * 60:  # clock wrapped past midnight
            day += 1
        prev_min = mins
        return datetime.combine(base_date + timedelta(days=day), datetime.min.time()) + timedelta(minutes=mins)

    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _TIME.match(line)
        if m:
            ts = stamp(int(m.group(1)), int(m.group(2)))
            cur_min = int(m.group(1)) * 60 + int(m.group(2))
            vals = {_KEYS[k.lower()]: v.strip() for k, v in _KV.findall(m.group(3)) if k.lower() in _KEYS}
            tel = Telemetry(
                ts=ts, location=vals.get("location", tel.location).lower(),
                altitude_m=_num(vals["altitude_m"]) if "altitude_m" in vals else tel.altitude_m,
                battery_pct=_num(vals["battery_pct"]) if "battery_pct" in vals else tel.battery_pct,
                speed_ms=_num(vals["speed_ms"]) if "speed_ms" in vals else tel.speed_ms,
                wind_ms=_num(vals["wind_ms"]) if "wind_ms" in vals else tel.wind_ms,
                status=vals.get("status", "ok").lower() if "status" in vals else "ok")
            items.append(tel)
            continue
        m = _FRAME.match(line)
        if m:
            if m.group(2):
                ts = stamp(int(m.group(2)), int(m.group(3)))
                cur_min = int(m.group(2)) * 60 + int(m.group(3))
            else:
                ts = datetime.combine(base_date + timedelta(days=day), datetime.min.time()) + timedelta(minutes=cur_min)
            items.append(FrameInput(ts=ts, description=m.group(4).strip(), frame_id=int(m.group(1)) if m.group(1) else None))
    order = {Telemetry: 0, FrameInput: 1}
    return [x for _, x in sorted(enumerate(items), key=lambda p: (p[1].ts, order[type(p[1])], p[0]))]


def feed_meta(text: str) -> Dict[str, str]:
    meta = {}
    for line in text.splitlines():
        m = re.match(r"#\s*(title|description)\s*:\s*(.+)", line.strip(), re.I)
        if m:
            meta[m.group(1).lower()] = m.group(2).strip()
    return meta


def list_scenarios() -> Dict[str, Dict[str, str]]:
    out = {}
    for p in sorted(SCEN_DIR.glob("*.txt")):
        text = p.read_text(encoding="utf-8")
        meta = feed_meta(text)
        out[p.stem] = {"title": meta.get("title", p.stem), "description": meta.get("description", ""), "text": text}
    return out


def load_feed(name: str) -> List[FeedItem]:
    return parse_feed_text((SCEN_DIR / f"{name}.txt").read_text(encoding="utf-8"))
