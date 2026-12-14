"""Frame-by-frame index in SQLite: structured tables + FTS5 full-text search (BM25) over frame captions.

Queryable by time (incl. ranges that wrap past midnight), by object (truck / person / F150 ...), by zone, by
activity, by free text. Same schema maps 1:1 to Postgres(+pgvector) / OpenSearch for production (see docs)."""
from __future__ import annotations

import re
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional

from .models import Alert, Detection, Telemetry, sev_rank, SEVERITIES
from .timeutil import TimeRange, to_minute

SCHEMA = """
CREATE TABLE IF NOT EXISTS telemetry(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, minute INTEGER, location TEXT,
  altitude_m REAL, battery_pct REAL, speed_ms REAL, wind_ms REAL, status TEXT);
CREATE TABLE IF NOT EXISTS frames(frame_id INTEGER PRIMARY KEY, ts TEXT, minute INTEGER, day TEXT, zone TEXT,
  description TEXT, caption TEXT, altitude_m REAL, battery_pct REAL, wind_ms REAL, n_detections INTEGER);
CREATE TABLE IF NOT EXISTS detections(id INTEGER PRIMARY KEY AUTOINCREMENT, frame_id INTEGER, ts TEXT, minute INTEGER,
  entity_id TEXT, obj_type TEXT, subtype TEXT, color TEXT, make_model TEXT, label TEXT, activity TEXT, zone TEXT,
  attributes TEXT, count INTEGER);
CREATE TABLE IF NOT EXISTS entities(entity_id TEXT PRIMARY KEY, label TEXT, obj_type TEXT, subtype TEXT, color TEXT,
  make_model TEXT, first_seen TEXT, last_seen TEXT, sightings INTEGER, entries INTEGER, zones TEXT);
CREATE TABLE IF NOT EXISTS logs(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, minute INTEGER, frame_id INTEGER,
  entity_id TEXT, obj_type TEXT, subtype TEXT, zone TEXT, text TEXT, context TEXT);
CREATE TABLE IF NOT EXISTS alerts(alert_id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, minute INTEGER, frame_id INTEGER,
  rule_id TEXT, severity TEXT, zone TEXT, entity_id TEXT, message TEXT, reason TEXT, recommendation TEXT);
CREATE INDEX IF NOT EXISTS ix_frames_minute ON frames(minute);
CREATE INDEX IF NOT EXISTS ix_det_frame ON detections(frame_id);
CREATE INDEX IF NOT EXISTS ix_det_subtype ON detections(subtype, obj_type);
CREATE INDEX IF NOT EXISTS ix_det_zone ON detections(zone);
CREATE INDEX IF NOT EXISTS ix_logs_minute ON logs(minute);
CREATE INDEX IF NOT EXISTS ix_alerts_minute ON alerts(minute);
"""

_STOP = {"the", "a", "an", "of", "in", "at", "show", "me", "all", "any", "events", "event", "frames", "frame", "what",
         "were", "was", "is", "are", "to", "and", "for", "with", "on", "did", "do", "there", "video", "about"}
_SYN = {"pickup": "truck", "pickups": "truck", "lorry": "truck", "trucks": "truck", "cars": "car", "sedan": "car",
        "vans": "van", "suvs": "suv", "people": "person", "persons": "person", "man": "person", "men": "person",
        "woman": "person", "women": "person", "vehicles": "vehicle", "animals": "animal", "dogs": "dog",
        "f-150": "f150", "motorbike": "motorcycle", "packages": "package"}


def canon_object(term: str) -> str:
    t = term.lower().strip()
    return _SYN.get(t, t)


def _row(r: sqlite3.Row) -> Dict[str, Any]:
    return dict(r)


class FrameIndex:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.fts = self._init_fts()
        self.last_query: tuple = ("", [])

    def _init_fts(self) -> bool:
        try:
            self.db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(frame_id UNINDEXED, content, "
                            "tokenize='porter unicode61')")
            return True
        except sqlite3.OperationalError:
            return False

    # -- writes ---------------------------------------------------------------------------------------------
    def add_telemetry(self, t: Telemetry) -> None:
        self.db.execute("INSERT INTO telemetry(ts,minute,location,altitude_m,battery_pct,speed_ms,wind_ms,status) "
                        "VALUES(?,?,?,?,?,?,?,?)", (t.ts.isoformat(), to_minute(t.ts), t.location, t.altitude_m,
                                                    t.battery_pct, t.speed_ms, t.wind_ms, t.status))

    def add_frame(self, frame_id: int, ts: datetime, zone: str, description: str, caption: str, tel: Telemetry,
                  dets: List[Detection]) -> None:
        self.db.execute("INSERT OR REPLACE INTO frames VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                        (frame_id, ts.isoformat(), to_minute(ts), ts.date().isoformat(), zone, description, caption,
                         tel.altitude_m, tel.battery_pct, tel.wind_ms, len(dets)))
        for d in dets:
            self.db.execute("INSERT INTO detections(frame_id,ts,minute,entity_id,obj_type,subtype,color,make_model,label,"
                            "activity,zone,attributes,count) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (frame_id, ts.isoformat(), to_minute(ts), d.entity_id, d.obj_type, d.subtype, d.color,
                             d.make_model, d.label, d.activity, d.zone, ", ".join(d.attributes), d.count))
        if self.fts:
            bag = " ".join([caption, description] + [f"{d.label} {d.subtype} {d.obj_type} {d.activity} {d.zone}" for d in dets])
            self.db.execute("INSERT INTO frames_fts(frame_id, content) VALUES(?,?)", (frame_id, bag))

    def add_log(self, ts: datetime, frame_id: int, d: Detection, text: str, context: str) -> None:
        self.db.execute("INSERT INTO logs(ts,minute,frame_id,entity_id,obj_type,subtype,zone,text,context) VALUES(?,?,?,?,?,?,?,?,?)",
                        (ts.isoformat(), to_minute(ts), frame_id, d.entity_id, d.obj_type, d.subtype, d.zone, text, context))

    def add_alert(self, a: Alert) -> None:
        cur = self.db.execute("INSERT INTO alerts(ts,minute,frame_id,rule_id,severity,zone,entity_id,message,reason,recommendation) "
                              "VALUES(?,?,?,?,?,?,?,?,?,?)", (a.ts.isoformat(), to_minute(a.ts), a.frame_id, a.rule_id,
                                                              a.severity, a.zone, a.entity_id, a.message, a.reason, a.recommendation))
        a.alert_id = cur.lastrowid

    def upsert_entity(self, e) -> None:
        self.db.execute("INSERT OR REPLACE INTO entities VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                        (e.entity_id, e.label, e.obj_type, e.subtype, e.color, e.make_model, e.first_seen.isoformat(),
                         e.last_seen.isoformat(), e.sightings, e.entries, " > ".join(e.zones)))

    # -- queries --------------------------------------------------------------------------------------------
    def _obj_sql(self, p: str, term: str, text_col: str):
        c = canon_object(term)
        return (f"({p}subtype = ? OR {p}obj_type = ? OR LOWER({text_col}) LIKE ?)", [c, c, f"%{c}%"])

    def _text_clause(self, text: str, where: list, params: list, cols: str = "f.caption || ' ' || f.description"):
        toks = [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]
        if not toks:
            return
        if self.fts:
            where.append("f.frame_id IN (SELECT frame_id FROM frames_fts WHERE frames_fts MATCH ?)")
            params.append(" OR ".join(f'"{t}"*' for t in toks))
        else:
            where.append("(" + " OR ".join(f"LOWER({cols}) LIKE ?" for _ in toks) + ")")
            params.extend(f"%{t}%" for t in toks)

    def query_frames(self, obj: Optional[str] = None, zone: Optional[str] = None, time_range: Optional[TimeRange] = None,
                     text: Optional[str] = None, activity: Optional[str] = None, color: Optional[str] = None,
                     limit: int = 500) -> List[Dict[str, Any]]:
        where: List[str] = []
        params: list = []
        join = "JOIN detections d ON d.frame_id = f.frame_id" if any([obj, zone, activity, color]) else ""
        if obj:
            s, p = self._obj_sql("d.", obj, "d.label || ' ' || COALESCE(d.make_model,'')")
            where.append(s); params += p
        if zone:
            where.append("d.zone = ?"); params.append(zone)
        if activity:
            where.append("d.activity = ?"); params.append(activity)
        if color:
            where.append("LOWER(d.color) = ?"); params.append(color.lower())
        if time_range:
            s, p = time_range.sql("f.minute")
            where.append(s); params += p
        if text:
            self._text_clause(text, where, params)
        sql = f"SELECT DISTINCT f.* FROM frames f {join}" + (" WHERE " + " AND ".join(where) if where else "") + \
              " ORDER BY f.ts, f.frame_id LIMIT ?"
        params.append(limit)
        self.last_query = (sql, params)
        frames = [_row(r) for r in self.db.execute(sql, params)]
        if frames:
            ids = [f["frame_id"] for f in frames]
            q = ",".join("?" * len(ids))
            by: Dict[int, list] = {}
            for r in self.db.execute(f"SELECT * FROM detections WHERE frame_id IN ({q}) ORDER BY id", ids):
                by.setdefault(r["frame_id"], []).append(_row(r))
            for f in frames:
                f["detections"] = by.get(f["frame_id"], [])
        return frames

    def query_logs(self, obj: Optional[str] = None, zone: Optional[str] = None, time_range: Optional[TimeRange] = None,
                   entity_id: Optional[str] = None, limit: int = 500) -> List[Dict[str, Any]]:
        where: List[str] = []
        params: list = []
        if obj:
            s, p = self._obj_sql("", obj, "text"); where.append(s); params += p
        if zone:
            where.append("zone = ?"); params.append(zone)
        if entity_id:
            where.append("entity_id = ?"); params.append(entity_id)
        if time_range:
            s, p = time_range.sql("minute"); where.append(s); params += p
        sql = "SELECT * FROM logs" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY ts, id LIMIT ?"
        params.append(limit)
        self.last_query = (sql, params)
        return [_row(r) for r in self.db.execute(sql, params)]

    def query_alerts(self, severities: Optional[List[str]] = None, min_severity: Optional[str] = None,
                     zone: Optional[str] = None, time_range: Optional[TimeRange] = None,
                     entity_id: Optional[str] = None) -> List[Dict[str, Any]]:
        where: List[str] = []
        params: list = []
        sevs = severities or ([s for s in SEVERITIES if sev_rank(s) >= sev_rank(min_severity)] if min_severity else None)
        if sevs:
            where.append(f"severity IN ({','.join('?' * len(sevs))})"); params += sevs
        if zone:
            where.append("zone = ?"); params.append(zone)
        if entity_id:
            where.append("entity_id = ?"); params.append(entity_id)
        if time_range:
            s, p = time_range.sql("minute"); where.append(s); params += p
        sql = "SELECT * FROM alerts" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY ts, alert_id"
        self.last_query = (sql, params)
        return [_row(r) for r in self.db.execute(sql, params)]

    def entities(self, obj_type: Optional[str] = None) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM entities" + (" WHERE obj_type = ?" if obj_type else "") + " ORDER BY first_seen"
        return [_row(r) for r in self.db.execute(sql, [obj_type] if obj_type else [])]

    def telemetry_series(self) -> List[Dict[str, Any]]:
        return [_row(r) for r in self.db.execute("SELECT * FROM telemetry ORDER BY ts, id")]

    def all_rows(self, table: str) -> List[Dict[str, Any]]:
        assert table in {"frames", "detections", "logs", "alerts", "entities", "telemetry"}
        return [_row(r) for r in self.db.execute(f"SELECT * FROM {table}")]

    def counts(self) -> Dict[str, int]:
        out = {}
        for t in ("frames", "detections", "entities", "alerts", "logs", "telemetry"):
            out[t] = self.db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        return out
