from detectors import Detection
from kitti import Box2D, KittiObject
from matching import estimates_for_cars, iou, match_cars


def car(left: float, right: float) -> KittiObject:
    return KittiObject("Car", 0, 0, Box2D(left, 0, right, 100), 4.0, 20.0)


def detection(left: float, right: float, score: float = 0.9) -> Detection:
    return Detection(Box2D(left, 0, right, 100), score, "car")


def test_iou_of_half_shifted_boxes():
    assert iou(Box2D(0, 0, 100, 100), Box2D(50, 0, 150, 100)) == 50 / 150


def test_each_car_gets_its_own_detection():
    cars = [car(0, 100), car(200, 300)]
    detections = [detection(205, 300), detection(0, 95)]
    assert match_cars(cars, detections) == [1, 0]


def test_a_detection_that_overlaps_too_little_is_a_miss():
    assert match_cars([car(0, 100)], [detection(60, 160)]) == [None]


def test_the_more_confident_detection_wins_a_shared_car():
    detections = [detection(0, 90, score=0.5), detection(5, 100, score=0.9)]
    assert match_cars([car(0, 100)], detections) == [1]


def test_missed_cars_get_no_estimate():
    cars = [car(0, 100), car(200, 300)]
    assert estimates_for_cars(cars, [detection(0, 100)], [12.5]) == [12.5, None]
