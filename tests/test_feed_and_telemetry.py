from datetime import datetime

from dsa import DroneSecurityAgent, parse_feed_text
from dsa.models import FrameInput, Telemetry


def test_brief_style_feed_parses_and_frames_take_last_time():
    feed = parse_feed_text("Time 00:01, location: gate\nFrame 1: blue truck at gate\n")
    assert isinstance(feed[0], Telemetry) and feed[0].location == "gate"
    assert isinstance(feed[1], FrameInput) and feed[1].ts.strftime("%H:%M") == "00:01" and feed[1].frame_id == 1


def test_clock_wrap_moves_to_next_day():
    feed = parse_feed_text("Time 23:50, location: main gate\nFrame 1 @00:05: person at main gate")
    assert feed[1].ts.date() > feed[0].ts.date()


def test_telemetry_values_carry_forward():
    feed = parse_feed_text("Time 10:00, location: garage, altitude: 40, battery: 80\nTime 10:05, battery: 79")
    assert feed[1].altitude_m == 40 and feed[1].battery_pct == 79 and feed[1].location == "garage"


def test_frame_is_joined_with_latest_telemetry_and_default_zone():
    a = DroneSecurityAgent()
    a.run(parse_feed_text("Time 09:00, location: garage, altitude: 31, battery: 77\nFrame 1: blue truck"))
    f = a.index.query_frames()[0]
    assert f["altitude_m"] == 31 and f["battery_pct"] == 77
    assert f["detections"][0]["zone"] == "garage"  # no zone in the text -> drone's location


def test_telemetry_alerts_battery_wind_altitude_gps(daily, emergency):
    rules = {a["rule_id"] for a in daily.index.query_alerts()}
    assert {"R_BATT_LOW", "R_BATT_CRIT", "R_WIND", "R_ALTITUDE"} <= rules
    rules_e = {a["rule_id"] for a in emergency.index.query_alerts()}
    assert {"R_GPS_LOST", "R_LINK_LOST"} <= rules_e
