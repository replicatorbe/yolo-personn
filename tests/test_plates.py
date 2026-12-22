from yolo_personn.models.plates import PlateReading, clean, compatible, contains, vote

BE = ["NLLLDDD", "LLLDDD"]


def reads(*texts, conf=0.98):
    return [PlateReading(t, (conf,) * len(t), 120) for t in texts]


def test_agreeing_readings_give_the_plate():
    result = vote(reads("1ABC234", "1ABC234", "1ABC234"), BE)
    assert (result.plate, result.complete, result.readings) == ("1ABC234", True, 3)


def test_two_readings_are_not_enough():
    assert vote(reads("1ABC234", "1ABC234"), BE) is None


def test_format_fixes_letter_digit_confusion():
    assert vote(reads("IABC234", "1A8C234", "1ABCZ34"), BE).plate == "1ABC234"


def test_without_format_nothing_is_guessed():
    assert vote(reads("AB0123", "ABO123", "AB0123"), []).plate == "AB?123"


def test_disagreement_or_low_confidence_becomes_unknown():
    assert vote(reads("1ABC234", "1ABC239", "1ABC234"), BE).plate == "1ABC23?"
    assert vote(reads("1ABC234", "1ABC234", "1ABC234", conf=0.5), BE) is None


def test_other_vehicle_in_frame_is_discarded():
    assert vote(reads("1ABC234", "9XYZ876", "1ABC234", "1ABC234"), BE).plate == "1ABC234"


def test_hopeless_readings_give_nothing():
    assert vote(reads("1ABC234", "7KLM890", "2PQR567"), BE) is None
    assert vote(reads("A", "", "B1"), BE) is None and vote([], BE) is None


def test_comparisons():
    assert clean("1-abc-234") == "1ABC234"
    assert compatible("1ABC23?", "1ABC234") and not compatible("1ABC23?", "1ABD234")
    assert not compatible("1ABC234", "ABC234")
    assert contains("1ABC234", "BC2") and contains("1A?C234", "ABC") and not contains("1ABC234", "ABD")


def test_sharp_readings_win_over_many_blurred_ones():
    blurred = reads(
        "BB7111", "3TT111", "1AI7710", "141111", "AD714", "1DTF716", "CBAS116", "1AD118", conf=0.6
    )
    result = vote(blurred + reads(*["1ABC234"] * 3) + blurred, ["NLLLDDD"])
    assert (result.plate, result.readings) == ("1ABC234", 3)
    assert vote(blurred + reads(*["1ABC234"] * 2), ["NLLLDDD"]) is None


def test_disagreeing_sharp_readings_stay_uncertain():
    result = vote(reads("1ABC234", "1ABC239", "1ABC234", "1ABC239"), ["NLLLDDD"])
    assert result.plate == "1ABC23?"
