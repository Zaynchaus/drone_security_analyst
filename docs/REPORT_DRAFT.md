# Report — Drone Security Analyst Agent  (DRAFT: personalise the ✏️ sections before submitting)

## 1. Approach and design
Problem broken into five pieces: (1) simulated feed, (2) perception, (3) memory/tracking, (4) alert rules, (5) index + Q&A,
with a dashboard on top. See `ARCHITECTURE.md` for the diagram and `FEATURE_SPEC.md` for requirements.
Key decision: **separate perception from reasoning.** Perception turns a frame into structured detections; everything else
(memory, rules, index, Q&A) is independent of how detections are produced, so a VLM can replace the text parser unchanged.

## 2. Assumptions
- Video is simulated as text descriptions + telemetry (as the brief allows). One object per clause (`;`-separated).
- One property with nine named zones (3 restricted); night = 22:00–05:00; a known-vehicle allow-list exists (white Toyota Hilux).
- "Today" = calendar day of the timestamp; a clock wrap past midnight rolls the date forward.

## 3. Tool choices (and why)
| Choice | Why | Alternative considered |
|---|---|---|
| Rule engine with memory instead of an LLM deciding alerts | Deterministic, auditable, testable, free per frame; every alert has a reason | LLM-per-frame: costly, non-deterministic, harder to test |
| SQLite + FTS5 | Zero-ops deploy, BM25 search, relational → portable | Chroma/pgvector (planned for semantic search at scale) |
| Streamlit | Fast, presentable dashboard deployable in minutes | React/FastAPI (more work for same result) |
| Parser behind a `Detection` contract | Swap for CLIP/BLIP/VLM later | Calling a VLM on text would add cost with no signal |
| LLM (Anthropic API or local HF model) writes the summary and phrases answers from retrieved evidence only; output validated, template fallback | Fluent AI summary without making alerts non-deterministic or key-dependent | Full RAG over raw frames |

## 4. What makes it different (experimentation & innovation)
- **Entity memory with coreference**: "blue truck at gate" and later "Blue Ford F150 parked at garage" resolve to one vehicle; plates settle ambiguity.
- **Behaviour over time, not single frames**: dwell-time loitering, multi-zone reconnaissance, repeat visits, unattended-object timers.
- **Escalation**: repeated HIGH alerts on one entity become CRITICAL (the prowler goes loiter → fence → back door → crowbar).
- **False-alarm control** (quiet-day scenario = zero alerts; staff, known vehicle, daytime visitors are not flagged).
- **Explainable alerts**: message + reason + recommended action; operators can change thresholds live in the sidebar.
- **Inject-live-data tab** to test emergencies on the running agent.

## 5. Testing
65 automated tests (`pytest`): parser (colours, make/model, plates, roles, groups, hazards, zone-word traps like "car park"),
feed/telemetry alignment and midnight rollover, logging format from the brief, index queries (object, synonym, time, wrapped
night range, zone, activity, colour, FTS5, combined), alert rules (loiter at 00:01, daytime downgrade, dwell, escalation,
dedupe, repeat visit, package timer, person down, telemetry), the quiet-day scenario (0 alerts), the emergency scenario
(fire, breach, GPS/link loss, midnight crossing) and Q&A. Dynamic-input and emergency scenarios are also in the dashboard.
✏️ Add: anything you tested manually and what you found/fixed.

## 6. Results
✏️ Paste screenshots + examples from the dashboard: frame captions, the 00:01 loitering alert, recon escalation, the
one-sentence summary, "show all truck events", "What objects were in the video?".

## 7. AI tool usage
✏️ Be specific and honest about *your* work, e.g.: which tool wrote which module, which prompts you wrote, what you rewrote
(rules thresholds? entity matching?), what the AI got wrong and how you caught it (the "gate left open" parse bug, the
"from garage roof" zone bug, duplicate night alerts → cooldown tuning).

## 8. New tools I learned
✏️ FTS5/BM25 and why prefix queries; entity re-identification; Streamlit AppTest… (only what is true for you).

## 9. Limitations and next steps
- Real video: decode keyframes (OpenCV), detect with YOLO, caption/ReID with a VLM/CLIP; keep the same `Detection` contract.
- Semantic frame search (CLIP embeddings + pgvector) alongside FTS5.
- Per-site learned baselines (normal delivery hours) to cut false positives; operator feedback loop on alerts.
- Streaming transport (Kafka), stateful workers, multi-drone/multi-site, authN/Z, alert delivery (SMS/Slack).
