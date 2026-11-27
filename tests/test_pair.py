import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from riverml.vision.pair import analyze_pair, auto_water_roi, main as pair_main


def _make_river_scene(
    *,
    water_bgr: tuple[int, int, int],
    pebbles: bool = False,
    milky_alpha: float = 0.0,
    blur_ksize: int = 0,
    tint_bgr: tuple[float, float, float] = (1.0, 1.0, 1.0),
    seed: int = 7,
) -> np.ndarray:
    """Синтетический кадр реки: верхняя половина — берег/небо, нижняя — вода."""
    h, w = 360, 480
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    # Небо (верх) и берег (середина)
    frame[:100, :] = (210, 180, 130)
    frame[100:160, :] = (60, 125, 70)

    # Однородная речная зона снизу
    rng = np.random.default_rng(seed)
    water = np.full((h - 160, w, 3), water_bgr, dtype=np.float64)
    if pebbles:
        # Текстура камней дна, видимая в прозрачной воде
        yy, xx = np.indices((h - 160, w))
        grid = (np.sin(xx * 0.45) * np.cos(yy * 0.45)) * 28.0
        noise = rng.normal(0.0, 10.0, size=(h - 160, w))
        pattern = (grid + noise)[..., None]
        water += pattern
    else:
        water += rng.normal(0.0, 2.0, size=water.shape)

    if blur_ksize > 1:
        k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
        water = cv2.GaussianBlur(np.clip(water, 0, 255).astype(np.uint8), (k, k), sigmaX=k / 2.0).astype(np.float64)

    if milky_alpha > 0.0:
        milk = np.array([235.0, 237.0, 239.0], dtype=np.float64)
        water = (1.0 - milky_alpha) * water + milky_alpha * milk

    frame[160:, :] = np.clip(water, 0.0, 255.0).astype(np.uint8)
    if tint_bgr != (1.0, 1.0, 1.0):
        scaled = frame.astype(np.float64) * np.array(tint_bgr, dtype=np.float64).reshape(1, 1, 3)
        frame = np.clip(scaled, 0.0, 255.0).astype(np.uint8)
    return frame


def test_synthetic_blue_to_orange_triggers_color(tmp_path: Path):
    before = _make_river_scene(water_bgr=(200, 125, 45))
    after = _make_river_scene(water_bgr=(30, 125, 235))
    bp = tmp_path / "blue.png"
    ap = tmp_path / "orange.png"
    cv2.imwrite(str(bp), before)
    cv2.imwrite(str(ap), after)

    roi_b = auto_water_roi(before)
    assert roi_b[1] >= int(0.40 * before.shape[0])

    analysis, _, _ = analyze_pair(bp, ap, rois_path=tmp_path / "rois.yaml", pair_name="color_pair")
    assert analysis.dE > 6.0
    assert analysis.changed is True
    assert analysis.turbid_indicator is False
    assert analysis.event_type == "color"
    if analysis.classifier_proba is not None:
        assert analysis.classifier_pred == max(analysis.classifier_proba, key=analysis.classifier_proba.get)
        assert sum(analysis.classifier_proba.values()) == pytest.approx(1.0, abs=1e-5)


def test_synthetic_clear_to_milky_triggers_turbid(tmp_path: Path):
    # Прозрачная тонированная вода с хорошо видимыми камнями дна -> молочная взвесь
    clear = _make_river_scene(water_bgr=(165, 115, 45), pebbles=True, milky_alpha=0.0, blur_ksize=0)
    milky = _make_river_scene(water_bgr=(165, 115, 45), pebbles=True, milky_alpha=0.72, blur_ksize=15)
    bp = tmp_path / "clear.png"
    ap = tmp_path / "milky.png"
    cv2.imwrite(str(bp), clear)
    cv2.imwrite(str(ap), milky)

    analysis, _, _ = analyze_pair(bp, ap, rois_path=tmp_path / "rois.yaml", pair_name="turbid_pair")
    assert analysis.delta_L > 5.0
    assert analysis.delta_chroma < -2.0
    assert analysis.delta_texture < -5.0
    assert analysis.turbid_indicator is True
    assert analysis.changed is True
    assert analysis.event_type == "turbid"


def test_pair_unchanged_and_white_balance_toggle_and_cli(tmp_path: Path):
    base = _make_river_scene(water_bgr=(160, 130, 70), seed=1)
    tinted = _make_river_scene(water_bgr=(160, 130, 70), tint_bgr=(0.65, 0.95, 1.35), seed=2)
    bp = tmp_path / "base.png"
    tp = tmp_path / "tinted.png"
    cv2.imwrite(str(bp), base)
    cv2.imwrite(str(tp), tinted)

    fixed_roi = (80, 190, 320, 140)
    with_wb, _, _ = analyze_pair(bp, tp, before_roi=fixed_roi, after_roi=fixed_roi, wb=True, rois_path=None)
    no_wb, _, _ = analyze_pair(bp, tp, before_roi=fixed_roi, after_roi=fixed_roi, wb=False, rois_path=None)
    assert with_wb.dE < no_wb.dE
    assert no_wb.dE > 6.0

    # Идентичные кадры -> нет изменения (normal)
    same, _, _ = analyze_pair(bp, bp, before_roi=fixed_roi, after_roi=fixed_roi, rois_path=None)
    assert same.dE == pytest.approx(0.0, abs=1e-6)
    assert same.changed is False
    assert same.event_type == "normal"

    # Smoke-тест CLI
    out_png = tmp_path / "out.png"
    out_json = tmp_path / "out.json"
    rc = pair_main(
        [
            "--before",
            str(bp),
            "--after",
            str(tp),
            "--no-wb",
            "--rois",
            str(tmp_path / "cli_rois.yaml"),
            "--out-png",
            str(out_png),
            "--out-json",
            str(out_json),
        ]
    )
    assert rc == 0
    assert out_png.exists() and out_png.stat().st_size > 10_000
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["white_balance"] is False
    assert parsed["event_type"] == "color"
