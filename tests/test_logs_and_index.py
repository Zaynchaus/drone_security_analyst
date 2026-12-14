from datetime import datetime

from dsa import DroneSecurityAgent, parse_feed_text
from dsa.timeutil import TimeRange, parse_time_range


def test_truck_logged_correctly(daily):
    logs = [r["text"] for r in daily.index.query_logs(obj="truck")]
    assert "Blue Ford F150 spotted at main gate, 08:30." in logs
    assert "Blue Ford F150 spotted at garage, 12:00." in logs  # the exact format from the brief


def test_f150_entered_twice_and_is_one_entity(daily):
    f150 = [e for e in daily.index.entities("vehicle") if "F150" in e["label"]]
    assert len(f150) == 1 and f150[0]["entries"] == 2 and f150[0]["sightings"] == 5


def test_coreference_blue_truck_then_blue_ford_f150_is_same_vehicle():
    a = DroneSecurityAgent()
    a.run(parse_feed_text("Time 09:00, location: main gate\nFrame 1: blue truck at gate\nFrame 2 @09:20: Blue Ford F150 parked at garage"))
    ents = a.index.entities("vehicle")
    assert len(ents) == 1 and ents[0]["label"] == "Blue Ford F150"


def test_different_plates_are_different_vehicles():
    a = DroneSecurityAgent()
    a.run(parse_feed_text("Time 09:00, location: main gate\nFrame 1: white van, plate AB12CD34\nFrame 2 @09:05: white van, plate ZZ99YY88"))
    assert len(a.index.entities("vehicle")) == 2


def test_query_by_object(daily):
    frames = daily.index.query_frames(obj="truck")
    assert {f["frame_id"] for f in frames} >= {10, 12, 13, 14, 19, 20}
    assert all(any(d["subtype"] == "truck" for d in f["detections"]) for f in frames)


def test_query_by_object_synonyms(daily):
    assert daily.index.query_frames(obj="pickup") == daily.index.query_frames(obj="truck")
    assert daily.index.query_frames(obj="people") == daily.index.query_frames(obj="person")
    assert daily.index.query_frames(obj="f150")


def test_query_by_time(daily):
    frames = daily.index.query_frames(time_range=TimeRange(0, 60))
    assert [f["frame_id"] for f in frames] == [1, 2, 3, 4, 5, 6, 7]


def test_time_range_wrapping_past_midnight(daily):
    ids = [f["frame_id"] for f in daily.index.query_frames(time_range=parse_time_range("at night"))]
    assert 1 in ids and 26 in ids and 8 in ids and 12 not in ids


def test_query_by_zone_and_activity_and_color(daily):
    assert {f["frame_id"] for f in daily.index.query_frames(zone="back door")} == {4, 5}
    assert [f["frame_id"] for f in daily.index.query_frames(activity="loitering")] == [1]
    assert [f["frame_id"] for f in daily.index.query_frames(color="white", obj="van")] == [26, 27, 30]


def test_full_text_search_uses_fts5(daily):
    assert daily.index.fts
    assert daily.index.query_frames(text="crowbar")[0]["frame_id"] == 5
    assert any(f["frame_id"] == 23 for f in daily.index.query_frames(text="person lying on the ground"))


def test_combined_filters(daily):
    ids = [f["frame_id"] for f in daily.index.query_frames(obj="truck", time_range=TimeRange(11 * 60, 12 * 60 + 30))]
    assert ids == [19, 20]


def test_every_frame_is_indexed_with_caption(daily):
    frames = daily.index.query_frames()
    assert len(frames) == 30 and all(f["caption"] for f in frames)
    assert daily.index.counts()["frames"] == 30


def test_time_parser():
    assert str(parse_time_range("between 00:00 and 02:00")) == "00:00–02:00"
    assert str(parse_time_range("after midnight")) == "00:00–05:00"
    assert parse_time_range("at 12:00").contains(12 * 60)
    assert parse_time_range("after 6pm").start == 18 * 60
    assert parse_time_range("how many times did it enter") is None
