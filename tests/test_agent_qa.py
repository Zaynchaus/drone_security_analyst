import re

from dsa import DroneSecurityAgent, parse_feed_text
from dsa.models import Telemetry, FrameInput
from datetime import datetime


def test_video_summary_is_one_sentence_and_informative(daily):
    s = daily.summary()
    assert s.count(". ") == 0 and s.endswith(".") and "\n" not in s
    assert "30 frames" in s and "Blue Ford F150 entered 2×" in s and "most serious" in s


def test_follow_up_what_objects_were_in_the_video(daily):
    r = daily.ask("What objects were in the video?")
    assert r.intent == "objects"
    for needle in ("Blue Ford F150", "White van", "Dog", "Package", "Person (dark hoodie)"):
        assert needle in r.text


def test_follow_up_show_all_truck_events(daily):
    r = daily.ask("show all truck events")
    assert r.intent == "events" and "Blue Ford F150 spotted at garage, 12:00." in r.text


def test_follow_up_how_many_times(daily):
    assert "entered 2 time(s) (08:30, 11:55)" in daily.ask("How many times did the Ford F150 enter?").text


def test_follow_up_alerts_after_midnight(daily):
    r = daily.ask("Any alerts after midnight?")
    assert r.intent == "alerts" and "loitering at main gate, 00:01" in r.text
    assert "22:30" not in r.text


def test_follow_up_zone_and_time(daily):
    assert "loading dock" in daily.ask("what happened at the loading dock").text
    r = daily.ask("what happened between 22:00 and 23:59")
    assert "White van" in r.text and "Blue Ford" not in r.text


def test_follow_up_first_last_seen_battery_recommendations(daily):
    assert "first seen 22:30" in daily.ask("When was the white van first seen?").text
    assert "lowest 15%" in daily.ask("what was the drone battery").text
    assert daily.ask("what should we do?").intent == "recommendations"


def test_unknown_question_falls_back_gracefully(daily):
    r = daily.ask("banana smoothie recipe")
    assert r.intent == "search" and "couldn't find" in r.text


def test_dynamic_input_live_injection_raises_alert_immediately():
    a = DroneSecurityAgent()
    a.run(parse_feed_text("Time 10:00, location: main gate, altitude: 30, battery: 90"))
    r = a.ingest(FrameInput(ts=datetime(2026, 12, 12, 10, 5), description="Flames visible inside garage"))
    assert r.alerts and r.alerts[0].rule_id == "R_FIRE" and r.alerts[0].severity == "critical"
    r = a.ingest(Telemetry(ts=datetime(2026, 12, 12, 10, 6), location="garage", battery_pct=12))
    assert r.alerts[0].rule_id == "R_BATT_CRIT"


def test_memory_context_summary_tracks_path(daily):
    lines = daily.context_summary()
    hoodie = next(l for l in lines if "dark hoodie" in l)
    assert "main gate → perimeter fence → back door" in hoodie and "alert(s)" in hoodie


def test_frame_captions_are_meaningful(daily):
    f = daily.index.query_frames(time_range=None)[10]  # frame 11
    assert "White Toyota Hilux parked at parking lot" in f["caption"] and "battery" in f["caption"]
    quiet_frame = daily.index.query_frames(text="Empty yard")[0]
    assert "No activity detected" in quiet_frame["caption"]


class FakeLLM:
    available = True
    name = "fake:model"
    provider = "anthropic"

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def complete(self, system, user, max_tokens=300):
        self.calls.append(user)
        return self.reply


def _agent_with(llm):
    from dsa import load_feed
    a = DroneSecurityAgent(llm=llm)
    a.run(load_feed("daily_patrol"))
    return a


def test_model_written_summary_is_used_when_valid():
    llm = FakeLLM("A prowler tested the gate, fence and back door at midnight while a Ford F150 visited twice.")
    text, by_model = _agent_with(llm).summary_info()
    assert by_model and text.startswith("A prowler") and "Top alerts" in llm.calls[0]


def test_bad_model_output_falls_back_to_template():
    for bad in ("Two sentences here. Really two.", "", "ok"):
        text, by_model = _agent_with(FakeLLM(bad)).summary_info()
        assert not by_model and "30 frames" in text


def test_model_phrases_follow_up_answers_from_evidence():
    llm = FakeLLM("The Ford F150 entered twice, at 08:30 and 11:55.")
    r = _agent_with(llm).ask("How many times did the Ford F150 enter?")
    assert r.used_llm and "08:30" in llm.calls[-1] and r.text.startswith("The Ford")


def test_llm_disabled_without_keys():
    from dsa.llm import LLM
    assert not LLM().available and LLM(provider="off", api_key="x").name == "none"
