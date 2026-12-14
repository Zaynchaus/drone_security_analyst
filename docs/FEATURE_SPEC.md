# Feature spec — Drone Security Analyst Agent

## Value to a property owner
A docked drone patrols a fixed property every day, but nobody watches hours of footage. The agent turns the feed into
three things an owner actually uses: a **searchable memory** ("show all truck events", "when did the white van leave?"),
**immediate alerts with a recommended action** ("Person loitering at main gate, 00:01 → hold drone on station, notify guard"),
and a **daily one-sentence briefing**. Because it remembers across the whole day, it notices what a single frame cannot:
the same truck entering twice, a person moving gate → fence → back door, a package left for 10 minutes.

## Key requirements
1. **Understand telemetry and video together, as they arrive.** Two independent streams (telemetry samples, video frames) are
   aligned by timestamp (latest telemetry at or before each frame). Each frame yields structured detections (object, colour,
   make/model, clothing, activity, zone) that are logged with context and linked to a persistent entity across frames.
2. **Alert immediately, with reasons.** Rule-based, configurable and explainable: every alert carries severity, the reason it
   fired and a recommended action. Rules cover security (loitering, restricted zones, night presence, suspicious items,
   groups, reconnaissance, perimeter breach), safety (fire, smoke, person down, open gate, unattended object) and drone health
   (battery, altitude ceiling, wind, GPS/link loss). Cooldowns stop spam; repeated high alerts on the same entity escalate.
3. **Index every frame and answer follow-ups.** Frames are stored with timestamp, telemetry, caption and detections, queryable by
   time (including ranges past midnight), object, zone, activity and free text; the agent answers natural-language questions
   from that index.

## Out of scope for the prototype (see Next steps in the report)
Real video decoding and detection models, multi-drone fleets, live streaming transport, authentication.

## Acceptance examples
| Output | Example |
|---|---|
| Log | `Blue Ford F150 spotted at garage, 12:00.` |
| Alert | `Person (dark hoodie) loitering at main gate, 00:01.` |
| Index query | "show all truck events" → every frame with a truck, with timestamps |
