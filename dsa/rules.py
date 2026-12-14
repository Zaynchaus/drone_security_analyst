"""Alert rules. Each rule is explainable: every alert carries a message, the reason it fired and a recommended action.

Rules are evaluated per detection with *memory* (tracker state: visits, dwell time, zone path) and per telemetry
sample. A small engine adds three behaviours on top: cooldown de-duplication, per-entity escalation
(repeated HIGH alerts for the same entity become CRITICAL) and exclusive "families" so one behaviour doesn't
raise three alerts."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

from .models import Alert, Detection, Telemetry, hhmm, sev_rank
from .tracker import STAFF_ROLES, TrackUpdate
from .zones import is_restricted, resolve_zone


@dataclass
class RuleConfig:
    night_start: int = 22  # hour (inclusive)
    night_end: int = 5  # hour (exclusive)
    loiter_minutes: float = 3.0
    package_minutes: float = 10.0
    group_size: int = 3
    multi_zone_n: int = 3
    multi_zone_window_min: int = 30
    battery_warn: float = 30.0
    battery_critical: float = 20.0
    altitude_max_m: float = 120.0
    wind_warn_ms: float = 10.0
    wind_critical_ms: float = 15.0
    cooldown_min: float = 10.0
    escalate_after: int = 2
    known_vehicles: Tuple[str, ...] = ("white toyota hilux",)

    def is_night(self, ts: datetime) -> bool:
        h = ts.hour
        if self.night_start > self.night_end:
            return h >= self.night_start or h < self.night_end
        return self.night_start <= h < self.night_end


RULE_CATALOG = [
    ("R_PERIMETER_BREACH", "critical", "Person climbing/scaling the perimeter"),
    ("R_FIRE", "critical", "Fire / flames detected"),
    ("R_SMOKE", "high", "Smoke detected"),
    ("R_LOITER", "high/medium", "Person loitering (explicit, or same zone ≥ N min); HIGH at night or in restricted zones"),
    ("R_RESTRICTED_PERSON", "high", "Non-staff person in a restricted zone (fence line, back door, rooftop)"),
    ("R_SUSPICIOUS_BEHAVIOUR", "high/medium", "Sneaking, peering, tampering, looking around"),
    ("R_NIGHT_PERSON", "medium", "Non-staff person on site at night"),
    ("R_SUSPICIOUS_ITEM", "high", "Person carrying crowbar, bolt cutters, ladder, balaclava, weapon…"),
    ("R_GROUP_NIGHT", "high", "Group ≥ N people at night"),
    ("R_RECON", "high", "Same person across ≥ N zones within a short window (reconnaissance)"),
    ("R_PERSON_DOWN", "high", "Person lying on the ground / not moving (safety)"),
    ("R_NIGHT_VEHICLE", "medium", "Unknown vehicle on site at night (known vehicles are allow-listed)"),
    ("R_VEHICLE_RESTRICTED", "high", "Vehicle inside a restricted zone"),
    ("R_REPEAT_VISIT", "low", "Same vehicle/person entered ≥ 2 times today"),
    ("R_GATE_OPEN", "medium/high", "Gate/door/window open or forced (HIGH at night)"),
    ("R_FENCE_BREACH", "high", "Fence cut / breached / damaged"),
    ("R_UNATTENDED_OBJECT", "medium/high", "Package/bag unattended ≥ N min (HIGH at night)"),
    ("R_ANIMAL", "low", "Animal at night or in restricted zone"),
    ("R_FLOOD", "medium", "Flooding / spill"),
    ("R_BATT_CRIT", "high", "Drone battery ≤ critical threshold → return to dock"),
    ("R_BATT_LOW", "medium", "Drone battery ≤ warning threshold"),
    ("R_ALTITUDE", "medium", "Drone above the altitude ceiling"),
    ("R_WIND_HIGH", "high", "Wind above safe-flight limit"),
    ("R_WIND", "medium", "Wind above warning level"),
    ("R_GPS_LOST", "high", "GPS fix lost"),
    ("R_LINK_LOST", "high", "Command/control link lost"),
]

COOLDOWNS = {"R_NIGHT_VEHICLE": 60, "R_NIGHT_PERSON": 30, "R_FIRE": 5, "R_SMOKE": 5, "R_BATT_CRIT": 30, "R_BATT_LOW": 30, "R_WIND": 30, "R_WIND_HIGH": 30,
             "R_ALTITUDE": 30, "R_GPS_LOST": 30, "R_LINK_LOST": 30}


@dataclass
class Candidate:
    rule_id: str
    severity: str
    message: str
    reason: str
    recommendation: str
    family: Optional[str] = None
    zone_sensitive: bool = False


class RuleEngine:
    def __init__(self, cfg: Optional[RuleConfig] = None):
        self.cfg = cfg or RuleConfig()
        self._last: Dict[tuple, Tuple[datetime, int]] = {}
        self._history: Dict[str, List[Tuple[datetime, str]]] = defaultdict(list)

    # -- detections -----------------------------------------------------------------------------------------
    def evaluate_detection(self, d: Detection, u: TrackUpdate, ts: datetime) -> List[Alert]:
        fn = {"person": self._person, "vehicle": self._vehicle, "hazard": self._hazard, "structure": self._structure,
              "animal": self._animal, "object": self._object}.get(d.obj_type)
        cands = fn(d, u, ts) if fn else []
        return self._finalize(cands, ts, d.entity_id, d.zone)

    def _person(self, d: Detection, u: TrackUpdate, ts: datetime) -> List[Candidate]:
        cfg, t, zone, label = self.cfg, hhmm(ts), d.zone, d.label
        night, restricted = cfg.is_night(ts), is_restricted(d.zone)
        when = "at night" if night else "during the day"
        out: List[Candidate] = []
        if d.activity == "down":
            out.append(Candidate("R_PERSON_DOWN", "high", f"{label} down at {zone} and not moving, {t}.",
                                 "Person lying on the ground and not moving.",
                                 "Dispatch first responder and call emergency services; keep the drone overhead for live view."))
        if d.role in STAFF_ROLES:
            return out
        prim: List[Candidate] = []
        P = "person_primary"
        dwell_loiter = d.activity in ("standing", "present", "loitering") and u.dwell_min >= cfg.loiter_minutes
        if d.activity == "climbing":
            prim.append(Candidate("R_PERIMETER_BREACH", "critical", f"{label} climbing {zone}, {t}.",
                                  f"Climbing/scaling at {zone} {when}.",
                                  "Trigger siren and spotlight, dispatch guard and notify police.", P, True))
        if d.activity not in ("leaving", "down") and (d.activity == "loitering" or dwell_loiter):
            sev = "high" if (night or restricted) else "medium"
            how = f"stationary {u.dwell_min:.0f} min" if dwell_loiter and u.dwell_min > 0 else "explicit loitering"
            prim.append(Candidate("R_LOITER", sev, f"{label} loitering at {zone}, {t}.",
                                  f"{how.capitalize()} {when}" + (" in a restricted zone" if restricted else "") + ".",
                                  "Hold the drone on station, use spotlight/audio challenge and ask the on-site guard to verify.", P, True))
        if restricted and d.activity not in ("down",):
            prim.append(Candidate("R_RESTRICTED_PERSON", "high", f"{label} in restricted zone {zone}, {t}.",
                                  f"Non-staff person in restricted zone {when}.",
                                  "Send the nearest guard; keep the drone tracking and record clips.", P, True))
        if d.activity == "suspicious":
            prim.append(Candidate("R_SUSPICIOUS_BEHAVIOUR", "high" if (night or restricted) else "medium",
                                  f"{label} behaving suspiciously at {zone}, {t}.",
                                  f"Sneaking/peering/looking around {when}.",
                                  "Track the person and alert the guard.", P, True))
        if night and d.activity not in ("leaving", "down") and not d.items and d.count < cfg.group_size:
            prim.append(Candidate("R_NIGHT_PERSON", "medium", f"{label} detected at {zone} at night, {t}.",
                                  "Non-staff person on site during night hours.", "Verify against the visitor schedule.", P, True))
        if prim:
            out.append(max(prim, key=lambda c: sev_rank(c.severity)))
        if d.items:
            out.append(Candidate("R_SUSPICIOUS_ITEM", "high", f"{label} carrying {', '.join(d.items)} at {zone}, {t}.",
                                 f"Suspicious item(s): {', '.join(d.items)}.",
                                 "Treat as a possible break-in: dispatch guard, notify police, preserve footage.", "person_item", True))
        if night and d.count >= cfg.group_size:
            out.append(Candidate("R_GROUP_NIGHT", "high", f"Group of {d.count} people at {zone} at night, {t}.",
                                 f"Group of {d.count} (≥ {cfg.group_size}) on site at night.",
                                 "Possible coordinated intrusion: dispatch security and notify police.", "person_group", True))
        zones = u.entity.recent_zones(ts, cfg.multi_zone_window_min)
        if len(zones) >= cfg.multi_zone_n and (night or any(is_restricted(z) for z in zones)):
            out.append(Candidate("R_RECON", "high",
                                 f"{label} moved across {len(zones)} zones ({', '.join(zones)}) in "
                                 f"{cfg.multi_zone_window_min} min, {t}. Possible reconnaissance.",
                                 "Same entity seen in several zones in a short window, including night/restricted areas.",
                                 "Escalate to the control room and follow the person with the drone.", "person_recon"))
        return out

    def _vehicle(self, d: Detection, u: TrackUpdate, ts: datetime) -> List[Candidate]:
        cfg, t, zone = self.cfg, hhmm(ts), d.zone
        label = u.entity.label
        if any(k in label.lower() for k in cfg.known_vehicles):
            return []
        out: List[Candidate] = []
        night = cfg.is_night(ts)
        prim: List[Candidate] = []
        if is_restricted(zone) and d.activity != "leaving":
            prim.append(Candidate("R_VEHICLE_RESTRICTED", "high", f"{label} in restricted zone {zone}, {t}.",
                                  "Vehicle inside a restricted zone.", "Send a guard to verify the driver.", "vehicle_primary"))
        if night and d.activity != "leaving":
            prim.append(Candidate("R_NIGHT_VEHICLE", "medium", f"{label} at {zone} at night, {t}.",
                                  "Unknown vehicle on site during night hours.", "Check against the delivery/visitor schedule.", "vehicle_primary"))
        if prim:
            out.append(max(prim, key=lambda c: sev_rank(c.severity)))
        if u.new_entry and u.entries_today >= 2:
            out.append(Candidate("R_REPEAT_VISIT", "low", f"{label} has entered {u.entries_today} times today, {t}.",
                                 f"Vehicle entry #{u.entries_today} today.", "Confirm the repeat visit is expected.", "vehicle_repeat"))
        return out

    def _hazard(self, d: Detection, u: TrackUpdate, ts: datetime) -> List[Candidate]:
        t, zone = hhmm(ts), d.zone
        if d.subtype == "fire":
            return [Candidate("R_FIRE", "critical", f"Fire detected at {zone}, {t}.", "Flames visible in frame.",
                              "Call the fire brigade, sound the evacuation alarm and cut power to the area.")]
        if d.subtype == "smoke":
            return [Candidate("R_SMOKE", "high", f"Smoke detected at {zone}, {t}.", "Smoke visible in frame.",
                              "Dispatch guard to check the source; prepare to call the fire brigade.")]
        return [Candidate("R_FLOOD", "medium", f"{d.label} detected at {zone}, {t}.", "Water/spill hazard.",
                          "Send maintenance; isolate water supply or power if needed.")]

    def _structure(self, d: Detection, u: TrackUpdate, ts: datetime) -> List[Candidate]:
        t, zone = hhmm(ts), d.zone
        if d.activity == "breached":
            return [Candidate("R_FENCE_BREACH", "high", f"Fence breached at {zone}, {t}.", "Fence cut/damaged.",
                              "Dispatch a guard to inspect and secure the breach.")]
        night = self.cfg.is_night(ts)
        return [Candidate("R_GATE_OPEN", "high" if night else "medium", f"{d.subtype.capitalize()} left open at {zone}, {t}.",
                          f"{d.subtype.capitalize()} open/unsecured" + (" at night." if night else "."),
                          "Close and lock it; check the drone view for anyone who entered.")]

    def _animal(self, d: Detection, u: TrackUpdate, ts: datetime) -> List[Candidate]:
        if self.cfg.is_night(ts) or is_restricted(d.zone):
            return [Candidate("R_ANIMAL", "low", f"{d.label} at {d.zone}, {hhmm(ts)}.",
                              "Animal at night or in a restricted zone.", "No action unless it repeats; check for damage.")]
        return []

    def _object(self, d: Detection, u: TrackUpdate, ts: datetime) -> List[Candidate]:
        if d.activity != "unattended":
            return []
        night = self.cfg.is_night(ts)
        if night or u.dwell_min >= self.cfg.package_minutes:
            return [Candidate("R_UNATTENDED_OBJECT", "high" if night else "medium",
                              f"Unattended {d.subtype} at {d.zone}, {hhmm(ts)}.",
                              f"Left unattended {u.dwell_min:.0f} min" + (" at night." if night else "."),
                              "Have a guard inspect it; do not touch until verified.")]
        return []

    # -- telemetry ------------------------------------------------------------------------------------------
    def evaluate_telemetry(self, tel: Telemetry) -> List[Alert]:
        cfg, t = self.cfg, hhmm(tel.ts)
        zone = resolve_zone(tel.location) or tel.location
        c: List[Candidate] = []
        if tel.status != "charging":
            if tel.battery_pct <= cfg.battery_critical:
                c.append(Candidate("R_BATT_CRIT", "high", f"Drone battery critical ({tel.battery_pct:.0f}%), {t}.",
                                   f"Battery ≤ {cfg.battery_critical:.0f}%.", "Abort the patrol and return to the dock now."))
            elif tel.battery_pct <= cfg.battery_warn:
                c.append(Candidate("R_BATT_LOW", "medium", f"Drone battery low ({tel.battery_pct:.0f}%), {t}.",
                                   f"Battery ≤ {cfg.battery_warn:.0f}%.", "Finish the current leg and return to dock to charge."))
        if tel.altitude_m > cfg.altitude_max_m:
            c.append(Candidate("R_ALTITUDE", "medium", f"Drone altitude {tel.altitude_m:.0f} m exceeds the {cfg.altitude_max_m:.0f} m ceiling, {t}.",
                               "Altitude above the regulatory/safety ceiling.", "Descend to the patrol altitude."))
        if tel.wind_ms >= cfg.wind_critical_ms:
            c.append(Candidate("R_WIND_HIGH", "high", f"Wind {tel.wind_ms:.0f} m/s is unsafe for flight, {t}.",
                               f"Wind ≥ {cfg.wind_critical_ms:.0f} m/s.", "Return to dock and hold the patrol."))
        elif tel.wind_ms >= cfg.wind_warn_ms:
            c.append(Candidate("R_WIND", "medium", f"Strong wind {tel.wind_ms:.0f} m/s, {t}.",
                               f"Wind ≥ {cfg.wind_warn_ms:.0f} m/s.", "Reduce speed and monitor; be ready to return to dock."))
        if tel.status == "gps_lost":
            c.append(Candidate("R_GPS_LOST", "high", f"GPS fix lost near {zone}, {t}.", "Telemetry reports no GPS fix.",
                               "Switch to visual positioning or return-to-home; position data is unreliable."))
        if tel.status == "link_lost":
            c.append(Candidate("R_LINK_LOST", "high", f"Command link lost near {zone}, {t}.", "Telemetry reports link loss.",
                               "Drone should auto return-to-home; notify operator and treat live view as unavailable."))
        return self._finalize(c, tel.ts, None, zone)

    # -- engine ---------------------------------------------------------------------------------------------
    def _finalize(self, cands: List[Candidate], ts: datetime, entity_id: Optional[str], zone: str) -> List[Alert]:
        out: List[Alert] = []
        for c in sorted(cands, key=lambda c: -sev_rank(c.severity)):
            sev, reason = c.severity, c.reason
            if entity_id and sev == "high":
                prior = sum(1 for (t0, s) in self._history[entity_id]
                            if sev_rank(s) >= sev_rank("high") and (ts - t0) <= timedelta(minutes=120))
                if prior >= self.cfg.escalate_after:
                    sev = "critical"
                    reason += f" Escalated: {prior} earlier high-severity alerts for this entity."
            key = (c.family or c.rule_id, entity_id or "", zone if c.zone_sensitive else "")
            last = self._last.get(key)
            cd = COOLDOWNS.get(c.rule_id, self.cfg.cooldown_min)
            if last and (ts - last[0]) < timedelta(minutes=cd) and sev_rank(sev) <= last[1]:
                continue
            self._last[key] = (ts, sev_rank(sev))
            if entity_id:
                self._history[entity_id].append((ts, sev))
            out.append(Alert(ts=ts, rule_id=c.rule_id, severity=sev, message=c.message, zone=zone, reason=reason,
                             recommendation=c.recommendation, entity_id=entity_id))
        return out
