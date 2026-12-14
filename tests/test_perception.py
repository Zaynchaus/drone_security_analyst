import pytest

from dsa.perception import object_term, parse_description


def one(desc, zone="property"):
    d = parse_description(desc, zone)
    assert len(d) == 1, d
    return d[0]


def test_brief_example_blue_truck_at_gate():
    d = one("blue truck at gate")
    assert (d.obj_type, d.subtype, d.color, d.zone) == ("vehicle", "truck", "blue", "main gate")
    assert d.label == "Blue truck"


def test_make_model_is_extracted_and_f150_is_a_truck():
    d = one("Blue Ford F150 spotted at garage")
    assert d.make_model == "Ford F150" and d.subtype == "truck" and d.label == "Blue Ford F150"


def test_plate_is_extracted():
    assert one("White van entering main gate, plate ka05mn7788").plate == "KA05MN7788"


def test_person_attributes_activity_and_zone():
    d = one("Person in dark hoodie loitering near the main gate")
    assert d.obj_type == "person" and d.activity == "loitering" and d.zone == "main gate"
    assert d.attributes == ("dark hoodie",)


def test_group_count_and_items():
    d = one("Three people in dark clothing at loading dock carrying bolt cutters")
    assert d.count == 3 and d.items == ("bolt cutters",) and d.zone == "loading dock"


@pytest.mark.parametrize("text,role", [("Security guard in uniform walking at main gate", "guard"),
                                       ("Worker in hi-vis vest unloading boxes", "staff"),
                                       ("Delivery courier at main gate", "delivery"),
                                       ("Person at main gate", None)])
def test_roles(text, role):
    assert one(text).role == role


def test_multiple_clauses_one_object_each():
    d = parse_description("Blue Ford F150 parked at loading dock; Worker in hi-vis vest unloading boxes")
    assert [x.obj_type for x in d] == ["vehicle", "person"]
    assert d[1].activity == "unloading" and d[1].zone == "loading dock"


@pytest.mark.parametrize("text", ["Empty yard, no activity", "Nothing unusual", "All clear"])
def test_no_activity_gives_no_detections(text):
    assert parse_description(text) == []


def test_hazards_structures_objects_animals():
    assert one("Smoke rising from garage roof").zone == "garage"
    assert one("Flames visible inside garage").subtype == "fire"
    g = one("Main gate left open, no vehicle present")
    assert (g.obj_type, g.subtype, g.activity) == ("structure", "gate", "open")
    assert one("Unattended package near main gate").activity == "unattended"
    assert one("Stray dog near parking lot").subtype == "dog"


def test_zone_words_are_not_mistaken_for_objects():
    # 'car park' contains 'car'; 'loading dock' contains 'loading'
    d = one("Person standing at car park")
    assert d.obj_type == "person" and d.zone == "parking lot"


def test_person_down():
    assert one("Worker lying on the ground near loading dock, not moving").activity == "down"


def test_object_term_for_questions():
    assert object_term("show all truck events") == "truck"
    assert object_term("how many times did the Ford F150 enter") == "f150"
    assert object_term("any people at the car park?") == "person"
