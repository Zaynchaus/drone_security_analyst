"""Perception layer: turns a frame description into structured detections.

In production this is where a vision-language model / detector (YOLO, CLIP, a VLM captioner) sits.
For the prototype, frames are text descriptions ("Frame 1: blue truck at gate"), so perception is a
deterministic parser with the same output contract (`Detection`), which makes the rest of the pipeline
model-agnostic: swap this module for a VLM adapter and nothing downstream changes.
"""
from __future__ import annotations

import re
from typing import List, Optional

from .models import Detection, make_label
from .zones import resolve_zone, strip_zones

COLORS = ("black", "white", "blue", "red", "green", "yellow", "grey", "gray", "silver", "orange",
          "brown", "dark", "navy", "maroon", "beige", "purple", "pink")
_COL = "|".join(COLORS)

VEHICLE_SUBTYPES = {
    "pickup truck": "truck", "pick-up": "truck", "pickup": "truck", "truck": "truck", "lorry": "truck",
    "suv": "suv", "sedan": "car", "hatchback": "car", "car": "car", "minivan": "van", "van": "van",
    "motorcycle": "motorcycle", "motorbike": "motorcycle", "scooter": "motorcycle",
    "bicycle": "bicycle", "bus": "bus", "forklift": "forklift", "tractor": "tractor", "vehicle": "vehicle",
}
MODEL_INFO = {
    "f150": ("Ford F150", "truck"), "f-150": ("Ford F150", "truck"), "hilux": ("Toyota Hilux", "truck"),
    "ranger": ("Ford Ranger", "truck"), "transit": ("Ford Transit", "van"), "civic": ("Honda Civic", "car"),
    "swift": ("Maruti Swift", "car"), "scorpio": ("Mahindra Scorpio", "suv"),
    "innova": ("Toyota Innova", "van"), "creta": ("Hyundai Creta", "suv"),
}
MAKES = ("ford", "toyota", "honda", "tesla", "bmw", "audi", "mahindra", "tata", "maruti", "hyundai",
         "chevrolet", "nissan", "mercedes", "isuzu", "kia", "jeep")
_STOP = {"at", "near", "in", "on", "by", "with", "and", "is", "are", "was", "entering", "entered", "enters",
         "leaving", "leaves", "left", "parked", "parking", "arriving", "arrived", "exiting", "stopped", "via",
         "through", "from", "to", "the", "a", "plate", "spotted", "present", "idling"}

_VEH_KEYS = "|".join(re.escape(k) for k in sorted([*VEHICLE_SUBTYPES, *MODEL_INFO, *MAKES], key=len, reverse=True))
_VEH_RE = re.compile(rf"\b(?:{_VEH_KEYS})s?\b")
_VEH_COLOR_RE = re.compile(rf"\b({_COL})\s+(?:[a-z0-9\-]+\s+){{0,2}}?(?:{_VEH_KEYS})s?\b")

_NEG = re.compile(r"\bno (?:\w+ )?(?:activity|movement|vehicles?|people|persons?|one|motion|threats?|incidents?)\b(?: present)?"
                  r"|\bnobody\b|\bnothing\b|\ball clear\b")
_PERSON_RE = re.compile(r"\b(persons?|people|man|men|woman|women|guards?|workers?|intruders?|visitors?|pedestrians?|"
                        r"individuals?|figures?|couriers?|someone|staff|employees?|technicians?|cleaners?|"
                        r"trespassers?|suspects?|crowd|group|teenagers?|youths?)\b")
_NUM = r"\d+|two|three|four|five|six|seven|eight"
_NUMMAP = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}
_GARMENT = re.compile(rf"\b(?:(?:{_COL}|hi-?vis|high-?vis)\s+)?(?:hoodie|jacket|coat|cap|hat|helmet|vest|uniform|"
                      r"backpack|jeans|shirt|clothing|clothes|gloves)\b")
_ITEM = re.compile(r"\b(crowbars?|bolt cutters?|ladder|balaclava|ski mask|weapon|gun|knife|spray paint|"
                   r"flashlight|torch|lock ?picks?)\b")
_ANIMAL = re.compile(r"\b(dogs?|cats?|deer|cows?|cattle|monkeys?|boar|fox|snakes?|animals?|birds?)\b")
_OBJECT = re.compile(r"\b(packages?|parcels?|boxes|box|bags?|suitcase|luggage|backpack)\b")

_ACT = [
    ("climbing", r"climb\w*|scal(?:ing|es|ed)|jump\w* over|hopp\w* over"),
    ("down", r"lying on the ground|lying down|collapsed|fallen|man down|person down|not moving|unconscious|fell"),
    ("suspicious", r"sneak\w*|crouch\w*|hiding|hides|creeping|peering|looking into|looking around|scanning|"
                   r"trying (?:the )?(?:door|handle)|tampering|forcing"),
    ("loitering", r"loiter\w*|lingering|hanging around|casing"),
    ("entering", r"enter(?:ing|s|ed)?|arriv\w*|drives? in|driving in|pull\w* in|came in|coming in"),
    ("leaving", r"leav\w*|exit(?:ing|s|ed)?|depart\w*|drives? out|driving out|left"),
    ("unloading", r"unload\w*|loading"),
    ("running", r"run\w*|sprint\w*"),
    ("walking", r"walk\w*|strolling|approach\w*"),
    ("standing", r"standing|stands|waiting"),
    ("parked", r"parked|parking|stopped|stationary|idle"),
]
_ACT = [(n, re.compile(rf"\b(?:{p})\b")) for n, p in _ACT]
_VALID = {
    "vehicle": {"entering", "leaving", "parked", "unloading", "loitering", "present"},
    "person": {"climbing", "down", "suspicious", "loitering", "entering", "leaving", "unloading", "running",
               "walking", "standing", "present"},
}


def _activity(t: str, obj_type: str) -> str:
    act = "present"
    for name, rx in _ACT:
        if rx.search(t):
            act = name
            break
    valid = _VALID.get(obj_type)
    return act if (valid is None or act in valid) else "present"


def _int(tok: str) -> int:
    return int(tok) if tok.isdigit() else _NUMMAP.get(tok, 1)


def _color(c: Optional[str]) -> Optional[str]:
    return "grey" if c == "gray" else c


def _hazard(t: str) -> Optional[str]:
    if re.search(r"\b(fire|flames?|burning|blaze)\b", t):
        return "fire"
    if re.search(r"\bsmoke\b", t):
        return "smoke"
    if re.search(r"\b(flood\w*|water leak|leak)\b", t):
        return "flood"
    if re.search(r"\bspill\w*\b", t):
        return "spill"
    return None


def _structure(low: str):
    m = re.search(r"\b(gate|door|window|shutter)\b[^,.;]{0,30}?\b(open|ajar|unlocked|unsecured|unlatched|forced)\b"
                  r"|\b(open|ajar|unlocked|unsecured)\s+(gate|door|window|shutter)\b", low)
    if m:
        return (m.group(1) or m.group(4)), "open"
    if re.search(r"\bfence\b[^,.;]{0,25}?\b(cut|breach\w*|damaged|broken|torn|hole)\b"
                 r"|\b(?:cut|cutting|breached|damaged|broken|torn)\s+(?:the\s+)?(?:perimeter\s+)?fence\b"
                 r"|\bhole in (?:the )?fence\b", low):
        return "fence", "breached"
    return None


def _person(t: str, zone: str, raw: str) -> Optional[Detection]:
    if not _PERSON_RE.search(t):
        return None
    count = 1
    cm = re.search(rf"\b({_NUM})\s+(?:[a-z\-]+\s+){{0,2}}?(?:people|persons|men|women|individuals|intruders|figures|"
                   r"workers|guards|visitors|suspects|youths|teenagers|trespassers)\b", t)
    if cm:
        count = _int(cm.group(1))
    elif re.search(r"\bcouple of\b", t):
        count = 2
    elif re.search(r"\b(group|crowd)\b", t):
        count = 3
    attrs: List[str] = []
    for g in _GARMENT.finditer(t):
        a = re.sub(r"high-?vis|hi-?vis", "hi-vis", g.group(0))
        if a not in attrs:
            attrs.append(a)
    items: List[str] = []
    for i in _ITEM.finditer(t):
        it = i.group(1)
        it = "crowbar" if it.startswith("crowbar") else ("bolt cutters" if it.startswith("bolt") else it)
        if it not in items:
            items.append(it)
    role = None
    if re.search(r"\bguards?\b|\bsecurity\b", t):
        role = "guard"
    elif re.search(r"\b(courier|delivery)\b", t):
        role = "delivery"
    elif re.search(r"\b(staff|employees?|workers?|technicians?|cleaners?|uniform|hi-?vis|high-?vis)\b", t):
        role = "staff"
    act = _activity(t, "person")
    return Detection("person", "person", zone, act, attributes=tuple(attrs), items=tuple(items), role=role,
                     count=count, raw=raw, label=make_label("person", "person", role=role, count=count,
                                                           attributes=tuple(attrs)))


def _vehicle(t: str, zone: str, raw: str) -> Optional[Detection]:
    if not _VEH_RE.search(t):
        return None
    sub = None
    for key in sorted(VEHICLE_SUBTYPES, key=len, reverse=True):
        if re.search(rf"\b{re.escape(key)}s?\b", t):
            sub = VEHICLE_SUBTYPES[key]
            break
    make_model = msub = None
    for key, (mm, ms) in MODEL_INFO.items():
        if re.search(rf"\b{re.escape(key)}\b", t):
            make_model, msub = mm, ms
            break
    if not make_model:
        mk = re.search(rf"\b({'|'.join(MAKES)})\b(?:\s+([a-z0-9\-]+))?", t)
        if mk:
            make_model = mk.group(1).title()
            nxt = mk.group(2)
            if nxt and nxt not in _STOP and nxt not in VEHICLE_SUBTYPES and not re.fullmatch(_COL, nxt):
                make_model += " " + (nxt.upper() if any(c.isdigit() for c in nxt) else nxt.title())
    subtype = sub or msub or ("car" if make_model else "vehicle")
    cm = _VEH_COLOR_RE.search(t)
    color = _color(cm.group(1)) if cm else None
    pm = re.search(r"\bplate\b[:\s#\-]*([a-z0-9]{5,10})\b", t)
    plate = pm.group(1).upper() if pm else None
    act = _activity(t, "vehicle")
    return Detection("vehicle", subtype, zone, act, color=color, make_model=make_model, plate=plate, raw=raw,
                     label=make_label("vehicle", subtype, color, make_model))


def parse_clause(clause: str, default_zone: str = "property") -> List[Detection]:
    raw = clause.strip()
    low = re.sub(r"\s+", " ", _NEG.sub(" ", raw.lower())).strip()
    if not low:
        return []
    zone = resolve_zone(low, default_zone)
    t = strip_zones(low)
    t = re.sub(r"\bfire (truck|engine|exit|extinguisher)\b", r"emergency \1", t)
    t = re.sub(r"\b(?:staff|worker|guard|delivery|security)\s+(vehicle|car|truck|van|bike)\b", r"\1", t)
    dets: List[Detection] = []

    hz = _hazard(t)
    if hz:
        dets.append(Detection("hazard", hz, zone, "active", raw=raw, label=make_label("hazard", hz)))
    st = _structure(low)
    if st:
        dets.append(Detection("structure", st[0], zone, st[1], raw=raw, label=make_label("structure", st[0])))
    person = _person(t, zone, raw)
    if person:
        dets.append(person)
    veh = _vehicle(t, zone, raw)
    if veh:
        dets.append(veh)
    if not person and not veh:
        am = _ANIMAL.search(t)
        if am:
            sub = re.sub(r"s$", "", am.group(1)) if am.group(1) not in ("cattle",) else "cow"
            dets.append(Detection("animal", sub, zone, _activity(t, "animal"), raw=raw, label=make_label("animal", sub)))
    if not dets:
        om = _OBJECT.search(t)
        if om:
            sub = "package" if re.match(r"(package|parcel|box)", om.group(1)) else "bag"
            unattended = re.search(r"unattended|abandoned|left (?:behind|alone|unattended|at|near|by)|forgotten", t)
            dets.append(Detection("object", sub, zone, "unattended" if unattended else "present", raw=raw,
                                  label=make_label("object", sub)))
    return dets


def _split(desc: str) -> List[str]:
    parts = re.split(r"\s*[;|]\s*|(?<=[a-z0-9])\.\s+(?=[A-Z])", desc.strip())
    return [p.strip(" .") for p in parts if p and p.strip(" .")]


def parse_description(desc: str, default_zone: str = "property") -> List[Detection]:
    """One detection per object clause; clauses are separated by ';' (one object per clause)."""
    out: List[Detection] = []
    frame_zone = resolve_zone(desc, default_zone)  # clauses without their own zone inherit the frame's zone
    for clause in _split(desc):
        out.extend(parse_clause(clause, frame_zone))
    return out


# --- helpers for natural-language queries (used by the Q&A layer) -------------------------------------------
def object_term(text: str) -> Optional[str]:
    """Canonical object word in a question, e.g. 'trucks' -> 'truck', 'Ford F150' -> 'f150', 'people' -> 'person'."""
    t = strip_zones(text.lower())
    for key in MODEL_INFO:
        if re.search(rf"\b{re.escape(key)}\b", t):
            return key.replace("-", "")
    for mk in MAKES:
        if re.search(rf"\b{mk}\b", t):
            return mk
    rules = [
        (r"\b(trucks?|pickups?|lorry|lorries)\b", "truck"), (r"\bsuvs?\b", "suv"), (r"\bvans?\b", "van"),
        (r"\b(cars?|sedans?)\b", "car"), (r"\b(motorcycles?|motorbikes?|scooters?)\b", "motorcycle"),
        (r"\b(vehicles?)\b", "vehicle"),
        (r"\b(persons?|people|man|men|woman|women|intruders?|visitors?|couriers?|guards?|workers?|pedestrians?|"
         r"individuals?|trespassers?)\b", "person"),
        (r"\b(dogs?)\b", "dog"), (r"\banimals?\b", "animal"), (r"\b(packages?|parcels?)\b", "package"),
        (r"\b(fire|flames?)\b", "fire"), (r"\bsmoke\b", "smoke"),
    ]
    for pat, canon in rules:
        if re.search(pat, t):
            return canon
    return None


def color_term(text: str) -> Optional[str]:
    m = re.search(rf"\b({_COL})\b", text.lower())
    return _color(m.group(1)) if m else None
