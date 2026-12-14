"""Entity tracker: the agent's memory. Re-identifies the same vehicle/person across frames, counts visits,
measures dwell time and remembers the path taken through the property."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple

from .models import Detection, make_label

STAFF_ROLES = {"guard", "staff"}
PREFIX = {"vehicle": "V", "person": "P", "animal": "A", "object": "O", "hazard": "H", "structure": "S"}


def _role_compat(a: Optional[str], b: Optional[str]) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return a == b or (a in STAFF_ROLES and b in STAFF_ROLES)


@dataclass
class Entity:
    entity_id: str
    obj_type: str
    subtype: str
    first_seen: datetime
    last_seen: datetime
    color: Optional[str] = None
    make_model: Optional[str] = None
    plate: Optional[str] = None
    role: Optional[str] = None
    count: int = 1
    attributes: List[str] = field(default_factory=list)
    items: List[str] = field(default_factory=list)
    sightings: int = 0
    present: bool = False
    entries_by_day: Dict[date, int] = field(default_factory=dict)
    last_zone: Optional[str] = None
    dwell_start: Optional[datetime] = None
    zone_log: List[Tuple[datetime, str]] = field(default_factory=list)

    @property
    def label(self) -> str:
        return make_label(self.obj_type, self.subtype, self.color, self.make_model, self.role, self.count,
                          tuple(self.attributes))

    @property
    def entries(self) -> int:
        return sum(self.entries_by_day.values())

    @property
    def zones(self) -> List[str]:
        seen: List[str] = []
        for _, z in self.zone_log:
            if z not in seen:
                seen.append(z)
        return seen

    def recent_zones(self, now: datetime, window_min: float) -> List[str]:
        out: List[str] = []
        for t, z in self.zone_log:
            if (now - t) <= timedelta(minutes=window_min) and z not in out:
                out.append(z)
        return out

    def merge(self, d: Detection) -> None:
        self.color = self.color or d.color
        self.make_model = self.make_model or d.make_model
        self.plate = self.plate or d.plate
        self.role = self.role or d.role
        if self.subtype == "vehicle" and d.subtype != "vehicle":
            self.subtype = d.subtype
        for a in d.attributes:
            if a not in self.attributes:
                self.attributes.append(a)
        for i in d.items:
            if i not in self.items:
                self.items.append(i)


@dataclass
class TrackUpdate:
    entity: Entity
    is_new: bool
    new_entry: bool
    entries_today: int
    dwell_min: float
    zone_changed: bool


class Tracker:
    def __init__(self, anon_window_min: float = 30, staff_window_min: float = 360, dwell_gap_min: float = 10,
                 animal_window_min: float = 120):
        self.entities: Dict[str, Entity] = {}
        self.anon_window = anon_window_min
        self.staff_window = staff_window_min
        self.dwell_gap = dwell_gap_min
        self.animal_window = animal_window_min
        self._n: Dict[str, int] = {}

    # -- matching ------------------------------------------------------------------------------------------
    def _vehicle_ok(self, e: Entity, d: Detection) -> bool:
        if e.plate and d.plate:
            return e.plate == d.plate
        if e.subtype != "vehicle" and d.subtype != "vehicle" and e.subtype != d.subtype:
            return False
        if e.color and d.color and e.color != d.color:
            return False
        if e.make_model and d.make_model and e.make_model != d.make_model:
            return False
        return bool((e.color and e.color == d.color) or (e.make_model and e.make_model == d.make_model)
                    or (e.subtype != "vehicle" and e.subtype == d.subtype))

    def _person_ok(self, e: Entity, d: Detection, d_zone: str, ts: datetime) -> bool:
        if (e.count > 1) != (d.count > 1) or (e.count > 1 and e.count != d.count):
            return False
        if not _role_compat(e.role, d.role):
            return False
        a, b = set(e.attributes), set(d.attributes)
        if a and b:
            return a <= b or b <= a
        gap = (ts - e.last_seen).total_seconds() / 60
        if e.role in STAFF_ROLES:
            return gap <= self.staff_window
        return gap <= self.anon_window and e.last_zone == d_zone

    def match(self, d: Detection, ts: datetime) -> Optional[Entity]:
        cands: List[Entity] = []
        for e in self.entities.values():
            if e.obj_type != d.obj_type:
                continue
            if d.obj_type == "vehicle":
                ok = self._vehicle_ok(e, d)
            elif d.obj_type == "person":
                ok = self._person_ok(e, d, d.zone, ts)
            elif d.obj_type == "animal":
                ok = e.subtype == d.subtype and (ts - e.last_seen) <= timedelta(minutes=self.animal_window)
            else:  # hazard / structure / object: one entity per kind per zone
                ok = e.subtype == d.subtype and e.last_zone == d.zone
            if ok:
                cands.append(e)
        return max(cands, key=lambda e: e.last_seen) if cands else None

    # -- update ---------------------------------------------------------------------------------------------
    def update(self, d: Detection, ts: datetime) -> TrackUpdate:
        e = self.match(d, ts)
        is_new = e is None
        if is_new:
            p = PREFIX.get(d.obj_type, "X")
            self._n[p] = self._n.get(p, 0) + 1
            e = Entity(f"{p}{self._n[p]}", d.obj_type, d.subtype, ts, ts, d.color, d.make_model, d.plate, d.role, d.count)
            self.entities[e.entity_id] = e
        prev_last = e.last_seen
        e.merge(d)
        e.sightings += 1
        e.last_seen = ts

        new_entry = False
        if d.obj_type in ("vehicle", "person"):
            if d.activity == "leaving":
                e.present = False
            elif d.activity == "entering" or not e.present:
                day = ts.date()
                e.entries_by_day[day] = e.entries_by_day.get(day, 0) + 1
                e.present = True
                new_entry = True

        same_zone = e.last_zone == d.zone and not is_new
        if same_zone and (ts - prev_last) <= timedelta(minutes=self.dwell_gap) and e.dwell_start:
            pass  # continuing dwell
        else:
            e.dwell_start = ts
        dwell = (ts - e.dwell_start).total_seconds() / 60
        zone_changed = e.last_zone != d.zone
        if is_new or zone_changed:
            e.zone_log.append((ts, d.zone))
        e.last_zone = d.zone
        return TrackUpdate(e, is_new, new_entry, e.entries_by_day.get(ts.date(), 0), dwell, zone_changed and not is_new)
