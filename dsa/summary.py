"""Video summary (one sentence) and prioritised recommendations, derived from the agent's memory + alerts."""
from __future__ import annotations

import re
from datetime import datetime
from typing import Dict, List

from .models import SEVERITIES, sev_rank


def one_sentence_summary(agent) -> str:
    ix = agent.index
    fr = ix.all_rows("frames")
    if not fr:
        return "No frames have been processed yet."
    t0, t1 = fr[0]["ts"][11:16], fr[-1]["ts"][11:16]
    ents = ix.entities()
    veh = [e for e in ents if e["obj_type"] == "vehicle"]
    ppl = [e for e in ents if e["obj_type"] == "person"]
    haz = [e for e in ents if e["obj_type"] == "hazard"]
    alerts = ix.query_alerts()
    top = max(alerts, key=lambda a: (sev_rank(a["severity"]), -a["alert_id"]), default=None)
    repeat = [e for e in veh if e["entries"] >= 2]
    bits = [f"{len(veh)} vehicle{'s' if len(veh) != 1 else ''}"]
    if repeat:
        bits[-1] += f" (the {repeat[0]['label']} entered {repeat[0]['entries']}×)"
    bits.append(f"{len(ppl)} {'person or group' if len(ppl) == 1 else 'people/groups'}")
    if haz:
        bits.append(f"{len(haz)} hazard{'s' if len(haz) != 1 else ''}")
    s = f"Between {t0} and {t1} the drone analysed {len(fr)} frames, tracking " + ", ".join(bits[:-1]) + f" and {bits[-1]}"
    if not alerts:
        return s + ", and raised no alerts."
    n_hi = sum(1 for a in alerts if sev_rank(a["severity"]) >= sev_rank("high"))
    return s + f", and raised {len(alerts)} alert{'s' if len(alerts) != 1 else ''} ({n_hi} high or critical) — " \
               f"most serious: {top['message'].rstrip('.')}."


def recommendations(agent) -> List[Dict]:
    """Distinct recommended actions, most severe first, with when they were first triggered and how often."""
    by: Dict[str, Dict] = {}
    for a in agent.index.query_alerts():
        r = by.setdefault(a["recommendation"], {"action": a["recommendation"], "severity": a["severity"], "count": 0,
                                                "first": a["ts"][11:16], "example": a["message"]})
        r["count"] += 1
        if sev_rank(a["severity"]) > sev_rank(r["severity"]):
            r["severity"], r["example"] = a["severity"], a["message"]
    return sorted(by.values(), key=lambda r: (-sev_rank(r["severity"]), r["first"]))


def ai_summary(agent):
    """(sentence, written_by_model). The model gets only structured facts; its output is accepted only if it is a single
    sentence, otherwise we fall back to the deterministic sentence so the dashboard never shows a bad summary."""
    base = one_sentence_summary(agent)
    if not agent.llm.available or not agent.index.counts()["frames"]:
        return base, False
    alerts = sorted(agent.index.query_alerts(), key=lambda a: -sev_rank(a["severity"]))[:6]
    ents = [f"{e['label']} ({e['sightings']} sightings, {e['entries']} entries)" for e in agent.index.entities()
            if e["obj_type"] in ("vehicle", "person", "hazard")][:12]
    facts = (f"Draft: {base}\nTop alerts:\n" + "\n".join(f"- {a['severity']}: {a['message']}" for a in alerts) +
             "\nObjects:\n" + "\n".join(f"- {e}" for e in ents))
    out = agent.llm.complete("You summarise a drone security video for a property owner. Reply with exactly ONE sentence "
                             "(max 55 words) using only the facts given. No preamble.", facts, 150)
    if out:
        out = out.strip().strip('"')
        if "\n" not in out and len(re.findall(r"[.!?](?:\s|$)", out)) <= 1 and 5 <= len(out.split()) <= 80:
            return out, True
    return base, False
