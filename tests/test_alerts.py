from datetime import datetime

from conftest import alerts_of
from dsa import DroneSecurityAgent, RuleConfig, parse_feed_text


def run_text(text, cfg=None):
    a = DroneSecurityAgent(cfg)
    a.run(parse_feed_text(text))
    return a


def test_alert_raised_at_midnight_for_loitering_person(daily):
    a = alerts_of(daily, "R_LOITER", "00:01")
    assert len(a) == 1 and a[0]["severity"] == "high"
    assert a[0]["message"] == "Person (dark hoodie) loitering at main gate, 00:01."
    assert a[0]["recommendation"] and a[0]["reason"]


def test_same_behaviour_in_daytime_is_lower_severity():
    a = run_text("Time 12:00, location: main gate\nFrame 1: Person loitering at main gate")
    al = a.index.query_alerts()
    assert [x["severity"] for x in al] == ["medium"]


def test_dwell_time_turns_standing_into_loitering():
    a = run_text("Time 14:00, location: main gate\nFrame 1 @14:00: person standing at main gate\n"
                 "Frame 2 @14:02: person standing at main gate\nFrame 3 @14:04: person standing at main gate")
    al = a.index.query_alerts()
    assert len(al) == 1 and al[0]["rule_id"] == "R_LOITER" and al[0]["ts"][11:16] == "14:04"


def test_restricted_zone_and_multizone_recon_with_escalation(daily):
    assert alerts_of(daily, "R_RESTRICTED_PERSON", "00:06")[0]["severity"] == "high"
    recon = alerts_of(daily, "R_RECON")[0]
    assert recon["ts"][11:16] == "00:10" and recon["severity"] == "critical" and "Escalated" in recon["reason"]
    assert alerts_of(daily, "R_SUSPICIOUS_ITEM", "00:12")[0]["severity"] == "critical"


def test_same_behaviour_is_deduplicated_not_spammed(daily):
    # standing at the gate at 00:03 right after the 00:01 loiter alert -> no second alert
    assert alerts_of(daily, at="00:03") == []
    assert len(alerts_of(daily, "R_NIGHT_VEHICLE")) == 1


def test_repeat_visit_alert(daily):
    a = alerts_of(daily, "R_REPEAT_VISIT")
    assert len(a) == 1 and a[0]["ts"][11:16] == "11:55" and "entered 2 times today" in a[0]["message"]


def test_unattended_package_only_after_dwell(daily):
    assert alerts_of(daily, "R_UNATTENDED_OBJECT", "11:20") == []
    assert len(alerts_of(daily, "R_UNATTENDED_OBJECT", "11:30")) == 1


def test_person_down_safety_alert(daily):
    a = alerts_of(daily, "R_PERSON_DOWN")
    assert len(a) == 1 and a[0]["ts"][11:16] == "15:10" and a[0]["severity"] == "high"


def test_gate_open_and_night_vehicle_and_night_people(daily):
    assert alerts_of(daily, "R_GATE_OPEN")[0]["severity"] == "medium"
    assert alerts_of(daily, "R_NIGHT_VEHICLE", "22:30")
    assert alerts_of(daily, "R_NIGHT_PERSON", "22:45")


def test_known_vehicle_staff_and_daytime_visitors_raise_nothing(daily):
    quiet_times = {"05:32", "07:00", "07:10", "08:30", "08:45", "09:30", "11:15", "14:10", "20:05", "15:14"}
    assert not any(a["ts"][11:16] in quiet_times for a in daily.index.query_alerts())


def test_quiet_day_has_zero_false_alarms(quiet):
    assert quiet.index.query_alerts() == []
    assert "no alerts" in quiet.summary()


def test_emergency_fire_critical_and_perimeter_breach(emergency):
    assert alerts_of(emergency, "R_FIRE", "22:18")[0]["severity"] == "critical"
    assert alerts_of(emergency, "R_SMOKE", "22:16")[0]["severity"] == "high"
    assert alerts_of(emergency, "R_PERIMETER_BREACH", "22:40")[0]["severity"] == "critical"
    assert alerts_of(emergency, "R_PERSON_DOWN", "22:21")
    assert alerts_of(emergency, "R_GROUP_NIGHT")
    assert alerts_of(emergency, "R_SUSPICIOUS_ITEM")[0]["severity"] == "critical"


def test_emergency_crosses_midnight_and_fire_realerts(emergency):
    last = alerts_of(emergency, "R_FIRE")[-1]
    assert last["ts"].startswith("2026-12-13T00:06")


def test_rules_are_configurable():
    text = "Time 12:00, location: main gate\nFrame 1: Person loitering at main gate"
    a = run_text(text, RuleConfig(night_start=11, night_end=13))  # pretend noon is 'night'
    assert a.index.query_alerts()[0]["severity"] == "high"


def test_every_alert_has_reason_and_recommendation(daily, emergency):
    for ag in (daily, emergency):
        for a in ag.index.query_alerts():
            assert a["reason"] and a["recommendation"] and a["message"].endswith(".")
