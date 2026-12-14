"""Orchestrator: telemetry stream + frame stream -> perception -> tracking -> rules -> index, with running memory."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional

from .feed import FeedItem
from .index import FrameIndex
from .llm import LLM
from .models import Alert, Detection, FrameInput, Telemetry, hhmm
from .perception import parse_description
from .rules import RuleConfig, RuleEngine
from .tracker import Tracker, TrackUpdate
from .zones import resolve_zone

_VERB = {"present": "present", "entering": "entering", "leaving": "leaving", "parked": "parked", "loitering": "loitering",
         "standing": "standing", "walking": "walking", "running": "running", "climbing": "climbing", "down": "down",
         "suspicious": "acting suspiciously", "unloading": "unloading", "unattended": "unattended"}


@dataclass
class IngestResult:
    kind: str  # "frame" | "telemetry"
    ts: datetime
    frame_id: Optional[int] = None
    caption: str = ""
    telemetry: Optional[Telemetry] = None
    detections: List[Detection] = field(default_factory=list)
    logs: List[str] = field(default_factory=list)
    alerts: List[Alert] = field(default_factory=list)


class DroneSecurityAgent:
    def __init__(self, config: Optional[RuleConfig] = None, llm: Optional[LLM] = None, db_path: str = ":memory:"):
        self.cfg = config or RuleConfig()
        self.index = FrameIndex(db_path)
        self.tracker = Tracker()
        self.rules = RuleEngine(self.cfg)
        self.llm = llm or LLM()
        self.telemetry: Optional[Telemetry] = None
        self.results: List[IngestResult] = []
        self._next_frame = 1

    # -- ingestion --------------------------------------------------------------------------------------------
    def run(self, feed: List[FeedItem]) -> List[IngestResult]:
        return [self.ingest(x) for x in feed]

    def ingest(self, item: FeedItem) -> IngestResult:
        res = self._telemetry(item) if isinstance(item, Telemetry) else self._frame(item)
        self.results.append(res)
        return res

    def _telemetry(self, t: Telemetry) -> IngestResult:
        self.telemetry = t
        self.index.add_telemetry(t)
        alerts = self.rules.evaluate_telemetry(t)
        for a in alerts:
            self.index.add_alert(a)
        return IngestResult("telemetry", t.ts, telemetry=t, alerts=alerts)

    def _frame(self, f: FrameInput) -> IngestResult:
        fid = f.frame_id if f.frame_id is not None else self._next_frame
        self._next_frame = max(self._next_frame, fid) + 1
        tel = self.telemetry or Telemetry(ts=f.ts)  # as-of join: latest telemetry at or before the frame
        zone = resolve_zone(f.location or "") or resolve_zone(tel.location) or "property"
        dets = parse_description(f.description, zone)
        logs: List[str] = []
        alerts: List[Alert] = []
        parts: List[str] = []
        touched = {}
        for d in dets:
            u = self.tracker.update(d, f.ts)
            d.entity_id = u.entity.entity_id
            touched[u.entity.entity_id] = u.entity
            text, ctx = self._log(d, u, f.ts)
            logs.append(text)
            self.index.add_log(f.ts, fid, d, text, ctx)
            parts.append(self._caption_part(d, u, ctx))
            for a in self.rules.evaluate_detection(d, u, f.ts):
                a.frame_id = fid
                alerts.append(a)
        caption = f"{hhmm(f.ts)} · " + ("; ".join(parts) if parts else f"No activity detected at {zone}") + \
                  f" · drone {tel.altitude_m:.0f} m, battery {tel.battery_pct:.0f}%"
        self.index.add_frame(fid, f.ts, zone, f.description, caption, tel, dets)
        for e in touched.values():
            self.index.upsert_entity(e)
        for a in alerts:
            self.index.add_alert(a)
        return IngestResult("frame", f.ts, fid, caption, tel, dets, logs, alerts)

    @staticmethod
    def _context(d: Detection, u: TrackUpdate) -> str:
        bits = []
        if d.activity != "present":
            bits.append(_VERB.get(d.activity, d.activity))
        if u.is_new:
            bits.append("first sighting")
        if u.new_entry:
            bits.append(f"entry #{u.entries_today} today")
        if not u.is_new and not u.new_entry and u.entity.sightings >= 3:
            bits.append(f"seen {u.entity.sightings}× since {hhmm(u.entity.first_seen)}")
        if u.dwell_min >= 1 and d.obj_type in ("person", "object"):
            bits.append(f"in zone {u.dwell_min:.0f} min")
        return ", ".join(bits)

    def _log(self, d: Detection, u: TrackUpdate, ts: datetime):
        t = hhmm(ts)
        if d.obj_type == "hazard":
            return f"{d.label} detected at {d.zone}, {t}.", self._context(d, u)
        if d.obj_type == "structure":
            return f"{d.label} {d.activity} at {d.zone}, {t}.", self._context(d, u)
        return f"{d.label} spotted at {d.zone}, {t}.", self._context(d, u)

    @staticmethod
    def _caption_part(d: Detection, u: TrackUpdate, ctx: str) -> str:
        verb = "" if d.activity == "present" else " " + _VERB.get(d.activity, d.activity)
        if d.obj_type in ("hazard",):
            s = f"{d.label} at {d.zone}"
        elif d.obj_type == "structure":
            s = f"{d.label} {d.activity} at {d.zone}"
        else:
            s = f"{d.label}{verb} at {d.zone}"
        return f"{s} ({ctx})" if ctx else s

    # -- reasoning over memory ------------------------------------------------------------------------------
    def context_summary(self) -> List[str]:
        lines = []
        for e in self.tracker.entities.values():
            if e.obj_type in ("hazard", "structure"):
                continue
            path = " → ".join(e.zones)
            ent = f", {e.entries} entr{'y' if e.entries == 1 else 'ies'}" if e.obj_type in ("vehicle", "person") else ""
            n_alerts = len(self.index.query_alerts(entity_id=e.entity_id))
            lines.append(f"{e.label} [{e.entity_id}] — {e.sightings} sighting(s){ent}, {hhmm(e.first_seen)}–{hhmm(e.last_seen)}, "
                         f"path: {path}" + (f", {n_alerts} alert(s)" if n_alerts else ""))
        return lines

    def ask(self, question: str):
        from .qa import QA
        return QA(self).answer(question)

    def summary_info(self):
        """(one-sentence summary, written_by_model). Cached until new data arrives."""
        from .summary import ai_summary
        key = (len(self.results), self.llm.name)
        if getattr(self, "_sum_key", None) != key:
            self._sum_key, self._sum_val = key, ai_summary(self)
        return self._sum_val

    def summary(self) -> str:
        return self.summary_info()[0]

    def recommendations(self):
        from .summary import recommendations
        return recommendations(self)
