import yaml

from evalml.helpers import mentions

NAME = "holdout_stations.csv"


def _load(text):
    return yaml.safe_load(text)


def test_value_in_nested_filter_list():
    config = _load(
        """
input:
  with-pre-processors:
    pre_processors:
      - forward_transform_filter:
          per_valid_time:
            filters:
              - nudge_toward_observation:
                  holdout_station_file: holdout_stations.csv
"""
    )
    assert mentions(config, NAME)


def test_value_inside_longer_path():
    assert mentions(_load("holdout_station_file: ./data/holdout_stations.csv"), NAME)


def test_commented_reference_does_not_count():
    config = _load(
        """
nudge_toward_observation:
  max_dist: 50000
  #holdout_station_file: holdout_stations.csv # staged by evalml
"""
    )
    assert not mentions(config, NAME)


def test_keys_and_non_string_values_do_not_count():
    assert not mentions({NAME: 1, "a": [1, 2.0, None, True]}, NAME)


def test_empty_document():
    assert not mentions(_load(""), NAME)
