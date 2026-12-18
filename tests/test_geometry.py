import pytest

from synth import person
from yamratri.geometry import distance_to_polygon_edge, point_in_polygon, signed_distance, torso_angle_from_vertical

SQ = [(0.2, 0.2), (0.6, 0.2), (0.6, 0.6), (0.2, 0.6)]


def test_point_in_polygon():
    assert point_in_polygon((0.4, 0.4), SQ)
    assert not point_in_polygon((0.7, 0.4), SQ)
    tri = [(0, 0), (1, 0), (0, 1)]
    assert point_in_polygon((0.2, 0.2), tri) and not point_in_polygon((0.8, 0.8), tri)


def test_signed_distance():
    assert signed_distance((0.4, 0.4), SQ) == pytest.approx(-0.2)
    assert signed_distance((0.65, 0.4), SQ) == pytest.approx(0.05)
    assert distance_to_polygon_edge((0.6, 0.7), SQ) == pytest.approx(0.1)


def test_torso_angle():
    assert torso_angle_from_vertical((0, 0), (0, 10)) == pytest.approx(0)
    assert torso_angle_from_vertical((0, 0), (10, 0)) == pytest.approx(90)
    assert torso_angle_from_vertical((0, 0), (10, 10)) == pytest.approx(45)
    assert torso_angle_from_vertical((1, 1), (1, 1)) is None


def test_hip_fallback_to_bbox_bottom_center():
    d = person(1, (0.5, 0.5), "standing", kp_conf=0.2)
    hip, from_kp = d.hip_px(0.3)
    assert not from_kp
    assert hip == pytest.approx(((d.bbox[0] + d.bbox[2]) / 2, d.bbox[3]))
    hip2, from_kp2 = person(1, (0.5, 0.5), "standing").hip_px(0.3)
    assert from_kp2 and hip2 == pytest.approx((320, 240))
