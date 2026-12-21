from cbms2027.prepare_joint_labels import normal_candidate, parse_codes
import pytest


def test_normal_only():
    assert normal_candidate({"NORM":100, "SR":0}, {"426783006"})
    assert not normal_candidate({"SR":100}, {"426783006"})
    assert not normal_candidate({"NORM":0}, {"426783006"})
    assert not normal_candidate({"NORM":100, "SR":0, "MI":0}, {"426783006"})
    assert not normal_candidate({"NORM":100}, {"426783006","39732003"})


def test_codes():
    assert parse_codes("59118001, 713427006; 59118001") == {"59118001","713427006"}
    with pytest.raises(ValueError):
        parse_codes("invalid")
