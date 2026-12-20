"""CPU-only photometric effects. Never resample or warp the source image."""

import cv2
import numpy as np

DEFAULT_SCENARIOS = ("rain", "snow", "fog", "autumn", "lowlight")
SCENARIOS = DEFAULT_SCENARIOS + ("spring", "summer", "winter")


def _smooth_noise(rng, height, width):
    noise = rng.random((5, 5), dtype=np.float32)
    return cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)


def _vegetation(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    hue = np.clip((h - 45) / 18, 0, 1) * np.clip((165 - h) / 30, 0, 1)
    saturation = np.clip((s - 0.035) / 0.14, 0, 1)
    brightness = np.clip((v - 0.06) / 0.12, 0, 1)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mean = cv2.boxFilter(gray, -1, (9, 9))
    variance = np.maximum(cv2.boxFilter(gray * gray, -1, (9, 9)) - mean * mean, 0)
    texture = np.clip((np.sqrt(variance) - 0.012) / 0.035, 0, 1)
    return hsv, hue * saturation * brightness * texture


def _season(rgb, scenario):
    hsv, mask = _vegetation(rgb)
    changed = hsv.copy()
    if scenario == "autumn":
        changed[..., 0] = 18 + 0.16 * (hsv[..., 0] - 65)
        changed[..., 1] = np.minimum(hsv[..., 1] * 1.4 + 0.16, 0.85)
    elif scenario == "spring":
        changed[..., 0] = 88 + 0.3 * (hsv[..., 0] - 90)
        changed[..., 1] = np.minimum(hsv[..., 1] * 1.18, 0.9)
        changed[..., 2] = np.minimum(hsv[..., 2] * 1.06, 1)
    elif scenario == "summer":
        changed[..., 0] = 105 + 0.3 * (hsv[..., 0] - 90)
        changed[..., 1] = np.minimum(hsv[..., 1] * 1.25, 0.9)
        changed[..., 2] = hsv[..., 2] * 0.94
    else:
        changed[..., 0] = 40
        changed[..., 1] = hsv[..., 1] * 0.40
    converted = cv2.cvtColor(changed, cv2.COLOR_HSV2RGB)
    result = rgb * (1 - mask[..., None]) + converted * mask[..., None]
    if scenario == "winter":
        gray = cv2.cvtColor(result, cv2.COLOR_RGB2GRAY)[..., None]
        result = (0.85 * result + 0.15 * gray) * [0.95, 0.98, 1.03]
    return result


def apply_weather(image, scenario, strength=0.65, seed=43):
    """Apply a photometric weather/season/illumination shift, preserving exact shape."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("strength must be finite and in [0, 1]")
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected uint8 RGB image of shape (H, W, 3)")
    if strength == 0:
        return image.copy()
    rng = np.random.default_rng(seed)
    rgb = image.astype(np.float32) / 255
    height, width = image.shape[:2]
    scale = min(height, width) / 256
    if scenario in ("autumn", "spring", "summer", "winter"):
        result = _season(rgb, scenario)
    elif scenario == "fog":
        field = _smooth_noise(rng, height, width)
        transmission = np.exp(-(0.55 + 0.55 * field))[..., None]
        result = rgb * transmission + np.array([0.86, 0.89, 0.92]) * (1 - transmission)
    elif scenario == "lowlight":
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        linear *= 0.065
        result = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
        result *= [0.91, 0.97, 1.08]
        result += rng.normal(0, 0.003, rgb.shape).astype(np.float32)
    elif scenario == "rain":
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[..., None]
        result = (rgb * 0.78 + gray * 0.22) * [0.69, 0.73, 0.78]
        result = result * 0.94 + np.array([0.60, 0.64, 0.69]) * 0.06
        layer = np.zeros((height, width), np.float32)
        for _ in range(max(8, int(height * width / 320))):
            x, y = int(rng.integers(width)), int(rng.integers(height))
            length = max(2, int(rng.uniform(5, 12) * scale))
            cv2.line(
                layer,
                (x, y),
                (x - max(1, length // 3), y + length),
                float(rng.uniform(0.25, 0.60)),
                max(1, round(scale)),
                cv2.LINE_AA,
            )
        layer = cv2.GaussianBlur(layer, (0, 0), max(0.35, scale * 0.40))
        result = result * (1 - layer[..., None]) + layer[..., None] * np.array([0.76, 0.81, 0.86])
    else:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[..., None]
        result = (rgb * 0.70 + gray * 0.30) * [0.90, 0.94, 1.0]
        result = result * 0.88 + np.array([0.85, 0.88, 0.92]) * 0.12
        for near in (False, True):
            layer = np.zeros((height, width), np.float32)
            count = max(4, int(height * width / (1000 if near else 280)))
            for _ in range(count):
                x, y = int(rng.integers(width)), int(rng.integers(height))
                radius = max(1, round(scale * rng.uniform(1.0, 2.0) if near else scale * 0.5))
                cv2.circle(layer, (x, y), radius, float(rng.uniform(0.55, 1.0)), -1, cv2.LINE_AA)
            layer = cv2.GaussianBlur(layer, (0, 0), max(0.45, scale * (0.75 if near else 0.35)))
            result = result * (1 - layer[..., None]) + layer[..., None] * np.array([0.94, 0.97, 1.0])
    result = rgb + strength * (result - rgb)
    return np.round(np.clip(result, 0, 1) * 255).astype(np.uint8)
