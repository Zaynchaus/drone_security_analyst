"""Follow-up question answering over the agent's memory + index.

Intent routing is deterministic (testable); retrieval hits the same index the dashboard uses. If an LLM key is
configured the final wording is delegated to the LLM *with the retrieved evidence only* — it never sees the raw feed."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .index import canon_object
from .models import SEVERITIES, hhmm
from .perception import color_term, object_term
from .timeutil import TimeRange, parse_time_range
from .zones import ZONES, find_zones

HELP = ("I can answer questions about this video, for example: what objects were in the video, show all truck events, "
        "how many times did the Ford F150 enter, any alerts after midnight, what happened at the main gate, "
        "what was the drone battery, or give me a summary.")


@dataclass
class Answer:
    text: str
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    intent: str = ""
    used_llm: bool = False


class QA:
    def __init__(self, agent):
        self.a = agent
        self.ix = agent.index

    def answer(self, question: str) -> Answer:
        ans = self._route(question)
        if self.a.llm.available and ans.intent not in ("help",):
            ev = "\n".join(f"- {e.get('text') or e.get('message') or e}" for e in ans.evidence[:25])
            out = self.a.llm.complete(
                "You are a drone security analyst. Answer using ONLY the evidence given. Be concise (max 4 sentences).",
                f"Question: {question}\n\nDraft answer:\n{ans.text}\n\nEvidence:\n{ev}")
            if out:
                ans.text, ans.used_llm = out, True
        return ans

    # -- helpers ----------------------------------------------------------------------------------------------
    def _filters(self, q: str):
        zones = [z for _, _, z in find_zones(q)]
        sev = next((s for s in ("critical", "high", "medium", "low") if re.search(rf"\b{s}\b", q)), None)
        return {"obj": object_term(q), "zone": zones[0] if zones else None, "tr": parse_time_range(q),
                "sev": sev, "color": color_term(q)}

    def _entity_matches(self, obj: Optional[str], color: Optional[str] = None):
        out = []
        for e in self.ix.entities():
            c = canon_object(obj) if obj else None
            hay = " ".join([e["label"], e["subtype"], e["obj_type"], e["make_model"] or ""]).lower().replace("-", "")
            if c and c not in hay.split() and c not in hay:
                continue
            if color and (e["color"] or "") != color:
                continue
            out.append(e)
        return out

    @staticmethod
    def _fmt_log(r):
        return r["text"] + (f"  ({r['context']})" if r["context"] else "")

    @staticmethod
    def _fmt_alert(r):
        return f"[{r['severity'].upper()}] {r['ts'][11:16]} — {r['message']}"

    # -- routing ----------------------------------------------------------------------------------------------
    def _route(self, question: str) -> Answer:
        q = question.lower().strip()
        f = self._filters(q)
        specific = any([f["obj"], f["zone"], f["tr"]])

        if re.search(r"\b(help|what can you do)\b", q):
            return Answer(HELP, intent="help")
        if re.search(r"\b(summar\w*|overview|recap|briefing|tl;?dr)\b", q) or (
                re.search(r"\bwhat happened\b|\btell me about the video\b", q) and not specific):
            return self._summary()
        if re.search(r"\brecommend\w*|what should (we|i)|next steps?|actions? (to|should)", q):
            return self._recs()
        if re.search(r"what (objects|things|vehicles|people|did you (see|spot|detect))|which (objects|vehicles)|"
                     r"(objects|entities).*(video|feed|seen|detected)|what (was|were) in the (video|feed)|list (all )?(objects|entities)", q) \
                and not f["zone"] and not f["tr"]:
            return self._objects()
        if re.search(r"how many times|how often|\bvisits?\b|enter(ed)? (twice|\d)|how many entr", q):
            return self._entries(f)
        if re.search(r"\bhow many\b", q):
            return self._count(q, f)
        if re.search(r"first seen|last seen|when .*(first|last)|(first|last) (seen|appear|spotted)", q):
            return self._first_last(f)
        if re.search(r"battery|altitude|wind|telemetry|drone (status|health|path|route)|how high|flight", q):
            return self._telemetry()
        if re.search(r"alert|warning|threat|danger|critical|emergenc|suspicious|incident|unsafe|anything (wrong|unusual)|anomal|risk", q):
            return self._alerts(f)
        if re.search(r"loiter", q):
            rows = [a for a in self.ix.query_alerts(zone=f["zone"], time_range=f["tr"]) if a["rule_id"] == "R_LOITER"]
            if rows:
                return Answer(f"{len(rows)} loitering alert(s):\n" + "\n".join(f"- {self._fmt_alert(r)}" for r in rows),
                              [dict(r, text=self._fmt_alert(r)) for r in rows], "loitering")
            return Answer("Nobody was flagged as loitering.", [], "loitering")
        if specific or re.search(r"\b(show|list|find|events?|happen\w*|who|what)\b", q):
            ans = self._events(f)
            if ans.evidence:
                return ans
        return self._search(question)

    # -- intents ----------------------------------------------------------------------------------------------
    def _summary(self) -> Answer:
        s = self.a.summary()
        recs = self.a.recommendations()[:3]
        txt = s + ("\n\nTop actions:\n" + "\n".join(f"- [{r['severity'].upper()}] {r['action']}" for r in recs) if recs else "")
        return Answer(txt, [{"text": s}], "summary")

    def _recs(self) -> Answer:
        recs = self.a.recommendations()
        if not recs:
            return Answer("No alerts were raised, so no action is needed.", [], "recommendations")
        txt = "Recommended actions (most severe first):\n" + "\n".join(
            f"- [{r['severity'].upper()}] {r['action']} (first at {r['first']}, {r['count']}× — e.g. {r['example']})" for r in recs[:8])
        return Answer(txt, [{"text": f"{r['severity']}: {r['action']}"} for r in recs], "recommendations")

    def _objects(self) -> Answer:
        ents = [e for e in self.ix.entities() if e["obj_type"] not in ("structure",)]
        n = self.ix.counts()["frames"]
        if not ents:
            return Answer("I did not detect any objects in this video.", [], "objects")
        lines = []
        for e in ents:
            extra = f", {e['entries']} entr{'y' if e['entries'] == 1 else 'ies'}" if e["obj_type"] in ("vehicle", "person") else ""
            lines.append(f"- {e['label']}: {e['sightings']} sighting(s){extra}, {e['first_seen'][11:16]}–{e['last_seen'][11:16]}, {e['zones']}")
        kinds = {}
        for e in ents:
            kinds[e["obj_type"]] = kinds.get(e["obj_type"], 0) + 1
        head = f"Across {n} frames I tracked {len(ents)} distinct objects (" + ", ".join(f"{v} {k}{'s' if v != 1 else ''}" for k, v in kinds.items()) + "):"
        return Answer(head + "\n" + "\n".join(lines), [dict(e, text=e["label"]) for e in ents], "objects")

    def _entries(self, f) -> Answer:
        ents = [e for e in self._entity_matches(f["obj"], f["color"]) if e["obj_type"] in ("vehicle", "person")]
        if not ents:
            return Answer("I couldn't find a matching vehicle or person.", [], "entries")
        lines, ev = [], []
        for e in ents:
            logs = [r for r in self.ix.query_logs(entity_id=e["entity_id"]) if "entry #" in (r["context"] or "")]
            times = ", ".join(r["ts"][11:16] for r in logs)
            lines.append(f"{e['label']} entered {e['entries']} time(s)" + (f" ({times})" if times else "") + ".")
            ev += [dict(r, text=self._fmt_log(r)) for r in logs]
        return Answer("\n".join(lines), ev, "entries")

    def _count(self, q: str, f) -> Answer:
        if "frame" in q:
            n = self.ix.counts()["frames"]
            return Answer(f"{n} frames were indexed.", [], "count")
        if "alert" in q:
            n = len(self.ix.query_alerts(severities=[f["sev"]] if f["sev"] else None))
            return Answer(f"{n} alert(s)" + (f" with severity {f['sev']}" if f["sev"] else "") + ".", [], "count")
        ents = self._entity_matches(f["obj"], f["color"])
        ents = [e for e in ents if e["obj_type"] not in ("structure",)]
        label = f["obj"] or "object"
        return Answer(f"{len(ents)} distinct {label}(s): " + (", ".join(e["label"] for e in ents) or "none") + ".",
                      [dict(e, text=e["label"]) for e in ents], "count")

    def _first_last(self, f) -> Answer:
        ents = self._entity_matches(f["obj"], f["color"])
        if not ents:
            return Answer("I couldn't find a matching object.", [], "first_last")
        return Answer("\n".join(f"{e['label']}: first seen {e['first_seen'][11:16]} at {e['zones'].split(' > ')[0]}, "
                                f"last seen {e['last_seen'][11:16]}." for e in ents),
                      [dict(e, text=e["label"]) for e in ents], "first_last")

    def _telemetry(self) -> Answer:
        s = self.ix.telemetry_series()
        if not s:
            return Answer("No telemetry received yet.", [], "telemetry")
        b = [x["battery_pct"] for x in s]
        low = min(s, key=lambda x: x["battery_pct"])
        locs = []
        for x in s:
            if not locs or locs[-1] != x["location"]:
                locs.append(x["location"])
        txt = (f"Battery went from {b[0]:.0f}% to {b[-1]:.0f}% (lowest {low['battery_pct']:.0f}% at {low['ts'][11:16]}). "
               f"Altitude peaked at {max(x['altitude_m'] for x in s):.0f} m, wind peaked at {max(x['wind_ms'] for x in s):.0f} m/s. "
               f"{len(s)} telemetry samples; the drone covered: {', '.join(locs[:8])}{'…' if len(locs) > 8 else ''}.")
        al = [a for a in self.ix.query_alerts() if a["rule_id"].startswith(("R_BATT", "R_WIND", "R_ALT", "R_GPS", "R_LINK"))]
        if al:
            txt += "\nDrone-health alerts:\n" + "\n".join(f"- {self._fmt_alert(a)}" for a in al)
        return Answer(txt, [dict(a, text=a["message"]) for a in al] or [dict(x, text=x["location"]) for x in s[:20]], "telemetry")

    def _alerts(self, f) -> Answer:
        rows = self.ix.query_alerts(severities=[f["sev"]] if f["sev"] else None, zone=f["zone"], time_range=f["tr"])
        scope = " ".join(x for x in [f"with severity {f['sev']}" if f["sev"] else "", f"at {f['zone']}" if f["zone"] else "",
                                     f"during {f['tr']}" if f["tr"] else ""] if x)
        if not rows:
            return Answer("No alerts" + (f" {scope}" if scope else "") + ".", [], "alerts")
        head = f"{len(rows)} alert(s)" + (f" {scope}" if scope else "") + ":"
        return Answer(head + "\n" + "\n".join(f"- {self._fmt_alert(r)}\n    → {r['recommendation']}" for r in rows[:15]),
                      [dict(r, text=self._fmt_alert(r)) for r in rows], "alerts")

    def _events(self, f, activity: Optional[str] = None) -> Answer:
        logs = self.ix.query_logs(obj=f["obj"], zone=f["zone"], time_range=f["tr"])
        if activity:
            ids = {fr["frame_id"] for fr in self.ix.query_frames(obj=f["obj"], activity=activity, zone=f["zone"], time_range=f["tr"])}
            logs = [r for r in logs if r["frame_id"] in ids]
        if not logs:
            return Answer("", [], "events")
        scope = " ".join(x for x in [f"for {f['obj']}" if f["obj"] else "", f"at {f['zone']}" if f["zone"] else "",
                                     f"during {f['tr']}" if f["tr"] else ""] if x)
        txt = f"{len(logs)} event(s){(' ' + scope) if scope else ''}:\n" + "\n".join(f"- {self._fmt_log(r)}" for r in logs[:20])
        if len(logs) > 20:
            txt += f"\n… and {len(logs) - 20} more."
        al = self.ix.query_alerts(zone=f["zone"], time_range=f["tr"])
        if al and (f["zone"] or f["tr"]):
            txt += f"\nAlerts in this scope: {len(al)} (highest: {max(al, key=lambda a: SEVERITIES.index(a['severity']))['severity']})."
        return Answer(txt, [dict(r, text=self._fmt_log(r)) for r in logs], "events")

    def _search(self, question: str) -> Answer:
        frames = self.ix.query_frames(text=question, limit=10)
        if not frames:
            return Answer("I couldn't find anything matching that in the video. " + HELP, [], "search")
        return Answer(f"Closest {len(frames)} frame(s):\n" + "\n".join(f"- Frame {x['frame_id']}: {x['caption']}" for x in frames),
                      [dict(x, text=x["caption"]) for x in frames], "search")
