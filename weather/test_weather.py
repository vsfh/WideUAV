"""Unit tests verifying coordinate preservation and deterministic outputs."""

import cv2
import numpy as np
import pytest

from weather.effects import SCENARIOS, apply_weather
from weather.generate import quality_metrics, stable_seed


@pytest.fixture
def scene():
    image = np.full((128, 192, 3), (75, 90, 110), np.uint8)
    image[25:80, 35:95] = (200, 180, 160)
    image[85:105, 110:170] = (60, 120, 45)
    image[85:105:2, 110:170:2] = (90, 150, 65)
    return image


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_identity_and_reproducibility(scene, scenario):
    before = scene.copy()
    seed = stable_seed(43, "0001/150_0.png", scenario)
    result = apply_weather(scene, scenario, seed=seed)
    assert np.array_equal(apply_weather(scene, scenario, strength=0), scene)
    assert np.array_equal(result, apply_weather(scene, scenario, seed=seed))
    assert np.array_equal(scene, before)
    assert result.shape == scene.shape and result.dtype == np.uint8
    assert not np.array_equal(result, scene)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_object_edges_stay_at_original_coordinates(scene, scenario):
    result = apply_weather(scene, scenario)
    gray = cv2.cvtColor(result, cv2.COLOR_RGB2GRAY).astype(np.float32)
    for line, coordinate in ((gray[50], 34), (gray[50], 94), (gray[:, 65], 24), (gray[:, 65], 79)):
        local = np.abs(np.diff(line))[coordinate - 5 : coordinate + 6]
        assert abs(int(np.argmax(local)) - 5) <= 1


def test_fog_and_lowlight_change_exposure(scene):
    assert quality_metrics(scene, apply_weather(scene, "fog"))["output_luminance"] > quality_metrics(scene, scene)["source_luminance"]
    assert quality_metrics(scene, apply_weather(scene, "lowlight"))["output_luminance"] < 0.6 * quality_metrics(scene, scene)["source_luminance"]


def test_autumn_recolors_foliage_only(scene):
    result = apply_weather(scene, "autumn")
    assert np.array_equal(result[25:80, 35:95], scene[25:80, 35:95])
    assert result[95, 140, 0] > scene[95, 140, 0]
    assert result[95, 140, 1] < scene[95, 140, 1]


@pytest.mark.parametrize("strength", [-1, 1.1, float("nan")])
def test_invalid_strength(scene, strength):
    with pytest.raises(ValueError):
        apply_weather(scene, "rain", strength)


def test_randomness_depends_on_source_and_scenario():
    assert stable_seed(43, "a.png", "snow") != stable_seed(43, "b.png", "snow")
    assert stable_seed(43, "a.png", "snow") != stable_seed(43, "a.png", "rain")


def test_autumn_ignores_flat_green_surfaces():
    image = np.full((128, 192, 3), (93, 110, 85), np.uint8)
    assert np.array_equal(apply_weather(image, "autumn"), image)
