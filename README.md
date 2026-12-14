# Drone Security Analyst Agent

A docked drone watches a property. This prototype ingests **simulated telemetry + video frames**, recognises vehicles/people/hazards,
logs them with context, raises **explainable alerts**, **indexes every frame** (SQLite + FTS5) and answers **follow-up questions**.

```
streamlit run app.py        # dashboard
python -m pytest -q         # 65 tests
```

| Brief item | Where |
|---|---|
| Feature spec / architecture | `docs/FEATURE_SPEC.md`, `docs/ARCHITECTURE.md` (also in the app's *Design* tab) |
| Simulated telemetry + frames | `dsa/feed.py`, `dsa/scenarios/*.txt` (`Time 00:01, location: gate` / `Frame 1: blue truck at gate`) |
| Detect objects/events, log with context | `dsa/perception.py`, `dsa/tracker.py`, `dsa/agent.py` |
| Alert rules | `dsa/rules.py` (25 rules, configurable in the sidebar) |
| Frame-by-frame index | `dsa/index.py` (query by time / object / zone / activity / text) |
| Tests | `tests/` |
| Dashboard, video summary, follow-ups | `app.py`, `dsa/summary.py`, `dsa/qa.py` |
| Report / video drafts | `docs/REPORT_DRAFT.md`, `docs/VIDEO_SCRIPT.md` |

## AI model (optional)
The app works fully without a model (template summary, rule-based answers). To get an **AI-written one-sentence summary** and
LLM-phrased answers (built only from retrieved evidence; bad output falls back to the template):
- **Anthropic API:** paste a key in the sidebar → *AI model*, or `set ANTHROPIC_API_KEY=...` (Windows) / `export ANTHROPIC_API_KEY=...` before `streamlit run app.py`.
- **Local Hugging Face:** `pip install transformers torch`, then set `DSA_HF_MODEL=google/flan-t5-base` and choose *Local Hugging Face* (untested on my side; downloads the model on first use).

## Deploy (needs a public link)
- **Streamlit Community Cloud**: push this folder to GitHub → *New app* → `app.py`.
- **Hugging Face Spaces**: create a Docker Space and upload this folder (the `Dockerfile` serves on port 7860).
- **Render/Railway**: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`.

## Feed format
```
Time 00:01, location: main gate, altitude: 30, battery: 91, wind: 3, status: ok
Frame 1: blue truck at gate                      # takes the last Time line
Frame 2 @00:03: Person in dark hoodie standing at main gate; Blue Ford F150 parked at garage   # one object per ';' clause
```
