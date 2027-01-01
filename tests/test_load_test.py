from src.eval.load_test import percentile


def test_percentile_empty_list():
    assert percentile([], 50) == 0.0
    assert percentile([], 95) == 0.0


def test_percentile_interpolates_correctly():
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert percentile(values, 50) == 30.0
    assert percentile(values, 95) == 48.0
    assert percentile(values, 0) == 10.0
    assert percentile(values, 100) == 50.0
