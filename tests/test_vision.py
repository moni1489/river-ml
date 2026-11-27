import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
import yaml

from riverml.schemas import CameraFeatures
from riverml.vision import (
    FeatureExtractor,
    MqttPublisher,
    bgr_to_cielab,
    compute_features,
    list_cameras,
    load_vision_config,
    normalize_by_gray_card,
    open_camera,
    save_vision_config,
    write_features_jsonl,
)
from riverml.vision.__main__ import main as vision_main

ROIS = {
    "water": (100, 20, 120, 100),
    "gray": (10, 20, 60, 60),
    "checker": (100, 140, 120, 80),
}


def _make_synthetic_frame(
    water_bgr: tuple[int, int, int] = (140, 130, 110),
    gray_bgr: tuple[int, int, int] = (128, 128, 128),
    checker_low: int = 30,
    checker_high: int = 220,
    checker_tile: int = 10,
    checker_blur_ksize: int = 0,
    foam_top_rows: int = 0,
    foam_bottom_rows: int = 0,
    water_noise_std: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    # Серая карточка
    gx, gy, gw, gh = ROIS["gray"]
    frame[gy : gy + gh, gx : gx + gw] = np.array(gray_bgr, dtype=np.uint8)

    # Область воды
    wx, wy, ww, wh = ROIS["water"]
    water_patch = np.full((wh, ww, 3), water_bgr, dtype=np.float64)
    if water_noise_std > 0:
        rng = np.random.default_rng(seed)
        water_patch += rng.normal(0.0, water_noise_std, size=water_patch.shape)
    water_u8 = np.clip(water_patch, 0, 255).astype(np.uint8)
    if foam_top_rows > 0:
        water_u8[:foam_top_rows, :] = (255, 255, 255)
    if foam_bottom_rows > 0:
        water_u8[-foam_bottom_rows:, :] = (255, 255, 255)
    frame[wy : wy + wh, wx : wx + ww] = water_u8

    # Шахматка
    cx, cy, cw, ch = ROIS["checker"]
    yy, xx = np.indices((ch, cw))
    board = (((yy // checker_tile) + (xx // checker_tile)) % 2) == 0
    checker_gray = np.where(board, checker_high, checker_low).astype(np.uint8)
    checker_bgr = np.repeat(checker_gray[..., None], 3, axis=2)
    if checker_blur_ksize > 1:
        k = checker_blur_ksize if checker_blur_ksize % 2 == 1 else checker_blur_ksize + 1
        checker_bgr = cv2.GaussianBlur(checker_bgr, (k, k), sigmaX=k / 2.0)
    frame[cy : cy + ch, cx : cx + cw] = checker_bgr

    return frame


def test_color_shift_produces_high_delta_e():
    base_frame = _make_synthetic_frame(water_bgr=(150, 140, 120))
    ext = FeatureExtractor(rois=ROIS, baseline_frames=15, smooth_frames=3)

    for i in range(15):
        f = ext.extract(base_frame, recv_ts=1000.0 + i)
        assert isinstance(f, CameraFeatures)
        assert f.dE == pytest.approx(0.0, abs=1e-6)
        assert f.dE_raw == pytest.approx(0.0, abs=1e-6)
        assert 0.0 <= f.L <= 100.0
        assert -128.0 <= f.a <= 127.0
        assert -128.0 <= f.b <= 127.0

    # Цветной сдвиг (вода порыжела/позеленела): одиночный кадр подавляется медианой из 3,
    # сырое значение dE_raw сразу > 5, а со 2-го кадра сглаженный dE > 5
    shifted = _make_synthetic_frame(water_bgr=(40, 120, 200))
    f_spike = ext.extract(shifted, recv_ts=1020.0)
    assert f_spike.dE_raw is not None and f_spike.dE_raw > 5.0
    assert f_spike.dE == pytest.approx(0.0, abs=1e-6)

    f_shift = ext.extract(shifted, recv_ts=1022.0)
    assert f_shift.dE > 5.0


def test_checkerboard_blur_increases_turbidity():
    clear_frame = _make_synthetic_frame(checker_low=20, checker_high=230, checker_tile=6)
    ext = FeatureExtractor(rois=ROIS, baseline_frames=3, smooth_frames=3)
    for i in range(3):
        f_clear = ext.extract(clear_frame, recv_ts=float(i))
        assert f_clear.turbidity == pytest.approx(0.0, abs=1e-6)
        assert f_clear.turbidity_raw == pytest.approx(0.0, abs=1e-6)

    # Сильное размытие шахматки (имитация взвеси/мутности): 1 кадр сглаживается, >= 2 проходят
    turbid_frame = _make_synthetic_frame(
        checker_low=20,
        checker_high=230,
        checker_tile=6,
        checker_blur_ksize=25,
    )
    f_spike = ext.extract(turbid_frame, recv_ts=10.0)
    assert f_spike.turbidity_raw is not None and f_spike.turbidity_raw > 0.3
    assert f_spike.turbidity == pytest.approx(0.0, abs=1e-6)

    f_turbid = ext.extract(turbid_frame, recv_ts=12.0)
    assert 0.3 < f_turbid.turbidity <= 1.0


def test_white_stripe_at_top_triggers_foam_frac():
    clean = _make_synthetic_frame(water_bgr=(140, 120, 90), foam_top_rows=0)
    f_clean = compute_features(clean, ROIS, baseline_lab=(50.0, 0.0, 0.0), baseline_contrast=0.8)
    assert f_clean.foam_frac == pytest.approx(0.0)

    # Белая полоса в верхних 20% ROI воды (10 строк из 20 верхних при h=100 → ~0.5)
    foamy = _make_synthetic_frame(water_bgr=(140, 120, 90), foam_top_rows=10)
    f_foamy = compute_features(foamy, ROIS, baseline_lab=(50.0, 0.0, 0.0), baseline_contrast=0.8)
    assert f_foamy.foam_frac > 0.0
    assert f_foamy.foam_frac == pytest.approx(0.5, abs=0.05)

    # Белая полоса снизу не должна попадать в верхние 20%
    bottom_white = _make_synthetic_frame(water_bgr=(140, 120, 90), foam_bottom_rows=15)
    f_bottom = compute_features(bottom_white, ROIS, baseline_lab=(50.0, 0.0, 0.0), baseline_contrast=0.8)
    assert f_bottom.foam_frac == pytest.approx(0.0)


def test_gray_card_normalization_and_texture():
    # Имитация тёплой/тусклой засветки: серая карточка ушла в (64, 96, 128)
    # И вода масштабирована теми же коэффициентами: (70, 90, 110)
    ref = _make_synthetic_frame(water_bgr=(140, 120, 110), gray_bgr=(128, 128, 128))
    tinted = _make_synthetic_frame(water_bgr=(70, 90, 110), gray_bgr=(64, 96, 128))

    norm = normalize_by_gray_card(tinted, ROIS["gray"], target=128.0)
    gray_patch = norm[ROIS["gray"][1] : ROIS["gray"][1] + ROIS["gray"][3], ROIS["gray"][0] : ROIS["gray"][0] + ROIS["gray"][2]]
    assert np.allclose(gray_patch.mean(axis=(0, 1)), [128.0, 128.0, 128.0], atol=1.5)

    f_ref = compute_features(ref, ROIS)
    f_tinted = compute_features(
        tinted,
        ROIS,
        baseline_lab=(f_ref.L, f_ref.a, f_ref.b),
        baseline_contrast=0.8,
    )
    assert f_tinted.dE < 1.5

    # Проверка текстуры (Лапласиан): шумная вода имеет существенно больший std лапласиана
    flat = _make_synthetic_frame(water_noise_std=0.0)
    rippled = _make_synthetic_frame(water_noise_std=18.0)
    assert compute_features(rippled, ROIS).texture > compute_features(flat, ROIS).texture + 5.0


def test_cielab_units_scale():
    white = np.full((10, 10, 3), 255, dtype=np.uint8)
    black = np.zeros((10, 10, 3), dtype=np.uint8)
    L_w, a_w, b_w = bgr_to_cielab(white)
    L_b, a_b, b_b = bgr_to_cielab(black)
    assert L_w.mean() == pytest.approx(100.0, abs=0.5)
    assert L_b.mean() == pytest.approx(0.0, abs=0.5)
    assert abs(a_w.mean()) < 1.0 and abs(b_w.mean()) < 1.0


def test_camera_features_schema_jsonl_and_config(tmp_path):
    # Дефолтный configs/vision.yaml валиден, содержит resolution == (1280, 720) и загружается
    default_cfg_path = Path("configs/vision.yaml")
    assert default_cfg_path.exists()
    cfg = load_vision_config(default_cfg_path)
    assert set(cfg.rois) == {"water", "gray", "checker", "surface"}
    assert cfg.node == "post-1"
    assert cfg.resolution == (1280, 720)
    assert cfg.smooth_frames == 3

    # Сохранение/загрузка копии конфига (ключ resolution: [w, h])
    copy_cfg = tmp_path / "vision.yaml"
    save_vision_config(cfg, copy_cfg)
    raw_saved = yaml.safe_load(copy_cfg.read_text(encoding="utf-8"))
    assert raw_saved["resolution"] == [1280, 720]
    assert "width" not in raw_saved and "height" not in raw_saved
    reloaded = load_vision_config(copy_cfg)
    assert reloaded.rois == cfg.rois
    assert reloaded.baseline_frames == cfg.baseline_frames
    assert reloaded.resolution == (1280, 720)

    # Обратная совместимость со старым форматом width/height без resolution
    legacy_cfg = tmp_path / "legacy_vision.yaml"
    legacy_cfg.write_text(
        yaml.safe_dump({"cam": 0, "node": "legacy", "width": 800, "height": 600}),
        encoding="utf-8",
    )
    loaded_legacy = load_vision_config(legacy_cfg)
    assert loaded_legacy.resolution == (800, 600)

    # Запись jsonl и валидация через CameraFeatures
    frame = _make_synthetic_frame()
    feat = compute_features(frame, ROIS, node="post-1", recv_ts=1234.5, frame_path="data/frames/test.jpg")
    out_jsonl = tmp_path / "camera.jsonl"
    write_features_jsonl(out_jsonl, feat)

    lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = CameraFeatures.model_validate_json(lines[0])
    assert parsed.node == "post-1"
    assert parsed.frame == "data/frames/test.jpg"
    assert json.loads(lines[0])["dE"] == pytest.approx(0.0)


def test_mqtt_publisher_version2_and_cli_run_smoke(tmp_path):
    fake_client = MagicMock()
    with patch("paho.mqtt.client.Client", return_value=fake_client) as mock_cls:
        import paho.mqtt.client as mqtt

        pub = MqttPublisher(host="127.0.0.1", port=1883)
        mock_cls.assert_called_once_with(mqtt.CallbackAPIVersion.VERSION2)
        feat = compute_features(_make_synthetic_frame(), ROIS, node="post-1", recv_ts=42.0)
        pub.publish(feat)
        pub.close()

        fake_client.connect_async.assert_called_once_with("127.0.0.1", 1883)
        fake_client.loop_start.assert_called_once()
        fake_client.publish.assert_called_once()
        topic, payload = fake_client.publish.call_args[0]
        assert topic == "water/post-1/camera"
        assert CameraFeatures.model_validate_json(payload).recv_ts == 42.0

    # Smoke-тест CLI `run` с замоканной камерой (без физического устройства)
    cfg = load_vision_config("configs/vision.yaml")
    cfg.rois = dict(ROIS)
    cfg_file = tmp_path / "vision.yaml"
    save_vision_config(cfg, cfg_file)

    fake_cap = MagicMock()
    fake_cap.read.return_value = (True, _make_synthetic_frame())
    out_jsonl = tmp_path / "out.jsonl"
    frames_dir = tmp_path / "frames"

    with patch("riverml.vision.__main__.open_camera", return_value=fake_cap):
        rc = vision_main(
            [
                "run",
                "--config",
                str(cfg_file),
                "--cam",
                "0",
                "--out",
                str(out_jsonl),
                "--frames-dir",
                str(frames_dir),
                "--interval",
                "0.0",
                "--frame-interval",
                "30.0",
                "--max-frames",
                "2",
            ]
        )
    assert rc == 0
    fake_cap.release.assert_called_once()
    rows = [CameraFeatures.model_validate_json(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert rows[0].frame is not None and Path(rows[0].frame).exists()
    assert rows[1].frame is None


def _make_fake_cap(
    *,
    opened: bool = True,
    actual_width: int | None = None,
    actual_height: int | None = None,
    fps: float = 30.0,
    backend: str = "DSHOW",
    frame_shape: tuple[int, int] = (720, 1280),
) -> MagicMock:
    props: dict[int, float] = {
        cv2.CAP_PROP_FRAME_WIDTH: 640.0,
        cv2.CAP_PROP_FRAME_HEIGHT: 480.0,
        cv2.CAP_PROP_FPS: fps,
    }
    events: list[str] = []

    def _set(prop: int, val: float) -> bool:
        events.append(f"set:{prop}={val}")
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            props[prop] = float(actual_width if actual_width is not None else val)
        elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
            props[prop] = float(actual_height if actual_height is not None else val)
        else:
            props[prop] = float(val)
        return True

    def _get(prop: int) -> float:
        events.append(f"get:{prop}")
        return props.get(prop, 0.0)

    def _read():
        events.append("read")
        h, w = frame_shape
        return True, np.zeros((h, w, 3), dtype=np.uint8)

    cap = MagicMock()
    cap.isOpened.return_value = opened
    cap.set.side_effect = _set
    cap.get.side_effect = _get
    cap.read.side_effect = _read
    cap.getBackendName.return_value = backend
    cap._events = events
    return cap


def test_open_camera_sets_1280x720_logs_actual_and_warns_on_mismatch(capsys):
    cap_ok = _make_fake_cap(actual_width=1280, actual_height=720)
    with patch("riverml.vision.capture.cv2.VideoCapture", return_value=cap_ok):
        ret = open_camera(0)
    assert ret is cap_ok
    cap_ok.set.assert_any_call(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap_ok.set.assert_any_call(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    err_ok = capsys.readouterr().err
    assert "1280x720" in err_ok
    assert "Предупреждение" not in err_ok

    cap_mismatch = _make_fake_cap(actual_width=640, actual_height=480)
    with patch("riverml.vision.capture.cv2.VideoCapture", return_value=cap_mismatch):
        open_camera(1, resolution=(1280, 720))
    cap_mismatch.set.assert_any_call(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap_mismatch.set.assert_any_call(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    err_mismatch = capsys.readouterr().err
    assert "640x480" in err_mismatch
    assert "1280x720" in err_mismatch
    assert "Предупреждение" in err_mismatch


def test_list_cameras_and_cmd_list_set_resolution_before_read(tmp_path, capsys):
    cap0 = _make_fake_cap(opened=True, actual_width=1280, actual_height=720, fps=30.0, backend="DSHOW")
    cap_closed = _make_fake_cap(opened=False)

    def _vc_factory(idx: int, api: int):
        return cap0 if idx == 0 else cap_closed

    with patch("riverml.vision.capture.cv2.VideoCapture", side_effect=_vc_factory):
        cams = list_cameras(max_index=2)

    assert len(cams) == 1
    assert cams[0].index == 0
    assert cams[0].width == 1280
    assert cams[0].height == 720
    # Проверяем, что set ширины/высоты выполнен до read()
    read_idx = cap0._events.index("read")
    set_w_idx = cap0._events.index(f"set:{cv2.CAP_PROP_FRAME_WIDTH}=1280")
    set_h_idx = cap0._events.index(f"set:{cv2.CAP_PROP_FRAME_HEIGHT}=720")
    assert set_w_idx < read_idx and set_h_idx < read_idx
    cap0.release.assert_called_once()

    # cmd_list с конфигом: выставляет resolution из конфига и печатает фактическое разрешение после set
    cfg_file = tmp_path / "vision.yaml"
    save_vision_config(load_vision_config("configs/vision.yaml"), cfg_file)
    cap_cli = _make_fake_cap(opened=True, actual_width=1280, actual_height=720, fps=30.0, backend="DSHOW")

    with patch("riverml.vision.capture.cv2.VideoCapture", side_effect=lambda i, api: cap_cli if i == 0 else cap_closed):
        rc = vision_main(["list", "--max-index", "2", "--config", str(cfg_file)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "cam=0: 1280x720 @ 30.00 fps [DSHOW]" in out
    cap_cli.set.assert_any_call(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap_cli.set.assert_any_call(cv2.CAP_PROP_FRAME_HEIGHT, 720)


def test_raw_contrast_unclipped_turbidity_and_frame_hash(tmp_path):
    # Базовый кадр со средним контрастом; следующий — с более высоким контрастом (C > C_base)
    base_frame = _make_synthetic_frame(checker_low=70, checker_high=180, checker_tile=6)
    sharper_frame = _make_synthetic_frame(checker_low=10, checker_high=245, checker_tile=6)

    ext = FeatureExtractor(rois=ROIS, baseline_frames=2, smooth_frames=3)
    f1 = ext.extract(base_frame, recv_ts=1.0)
    f2 = ext.extract(base_frame, recv_ts=2.0)
    assert f1.frame_hash is not None and len(f1.frame_hash) == 8
    assert f1.frame_hash == f2.frame_hash  # одинаковые кадры → одинаковый frame_hash

    f_sharp = ext.extract(sharper_frame, recv_ts=3.0)
    assert f_sharp.frame_hash != f1.frame_hash
    assert f_sharp.contrast is not None and f_sharp.contrast_base is not None
    assert f_sharp.contrast > f_sharp.contrast_base
    # turbidity_raw = 1 - C / C_base БЕЗ обрезки в 0 (отрицательное значение при росте контраста)
    assert f_sharp.turbidity_raw == pytest.approx(1.0 - f_sharp.contrast / f_sharp.contrast_base)
    assert f_sharp.turbidity_raw < 0.0
    # turbidity остаётся в [0, 1]
    assert f_sharp.turbidity == pytest.approx(0.0)

    # Проверяем запись новых полей в JSONL и валидацию без поломки схемы CameraFeatures
    out_jsonl = tmp_path / "debug_cam.jsonl"
    write_features_jsonl(out_jsonl, f_sharp)
    loaded = json.loads(out_jsonl.read_text(encoding="utf-8").strip())
    assert loaded["contrast"] == pytest.approx(f_sharp.contrast)
    assert loaded["contrast_base"] == pytest.approx(f_sharp.contrast_base)
    assert loaded["turbidity_raw"] == pytest.approx(f_sharp.turbidity_raw)
    assert loaded["frame_hash"] == f_sharp.frame_hash
    parsed = CameraFeatures.model_validate(loaded)
    assert parsed.turbidity_raw == pytest.approx(f_sharp.turbidity_raw)


def test_surface_roi_for_foam_and_union_in_config():
    from riverml.vision import union_roi

    cfg = load_vision_config("configs/vision.yaml")
    assert "surface" in cfg.rois
    assert cfg.rois["surface"] == union_roi(cfg.rois["water"], cfg.rois["checker"])

    # Если задан ROI "surface", пена ищется по всему "surface", а не только в верхних 20% "water"
    rois_with_surface = {
        **ROIS,
        "surface": union_roi(ROIS["water"], ROIS["checker"]),
    }
    frame = _make_synthetic_frame(water_bgr=(140, 120, 90), foam_top_rows=0)
    # Ставим белое пятно пены в зазоре между water и checker (внутри surface, но вне water)
    wx, wy, ww, wh = ROIS["water"]
    cx, cy, cw, ch = ROIS["checker"]
    gap_y1 = wy + wh
    gap_y2 = cy
    assert gap_y2 > gap_y1
    frame[gap_y1:gap_y2, wx : wx + ww] = (255, 255, 255)

    f_old = compute_features(frame, ROIS, baseline_lab=(50.0, 0.0, 0.0), baseline_contrast=0.8)
    f_surf = compute_features(frame, rois_with_surface, baseline_lab=(50.0, 0.0, 0.0), baseline_contrast=0.8)
    assert f_old.foam_frac == pytest.approx(0.0)
    assert f_surf.foam_frac > 0.0


def test_capture_photo_opens_warms_5_frames_and_releases():
    from riverml.vision import capture_photo

    cap = _make_fake_cap(opened=True, actual_width=1280, actual_height=720, frame_shape=(720, 1280))
    with patch("riverml.vision.capture.cv2.VideoCapture", return_value=cap):
        frame = capture_photo(0, resolution=(1280, 720), warmup_frames=5)
    assert frame.shape == (720, 1280, 3)
    assert cap._events.count("read") == 5
    cap.release.assert_called_once()


def test_photo_mode_burst_on_suspect_and_rolling_baseline_persistence(tmp_path):
    from riverml.schemas import EdgeState, Telemetry
    from riverml.vision.__main__ import PhotoController

    cache_path = tmp_path / "photo_baseline.json"
    frames_dir = tmp_path / "frames"
    base_frame = _make_synthetic_frame(water_bgr=(150, 140, 120))
    shifted_frame = _make_synthetic_frame(water_bgr=(40, 120, 200))

    ext = FeatureExtractor(
        rois=ROIS,
        node="post-1",
        baseline_frames=6,
        smooth_frames=1,
        baseline_rolling=True,
        baseline_cache_path=cache_path,
    )

    current_frame = base_frame
    emitted: list[CameraFeatures] = []
    sleeps: list[float] = []
    ctrl = PhotoController(
        ext,
        photo_interval_s=600.0,
        burst_on_suspect=3,
        burst_gap_s=2.0,
        burst_cooldown_s=60.0,
        frames_dir=frames_dir,
        node="post-1",
        capture_fn=lambda: current_frame,
        emit_fn=emitted.append,
        sleep_fn=sleeps.append,
        save_frames=False,
    )

    # 3 плановых снимка (по 600 с) заполняют базу и сохраняют photo_baseline.json
    t = 1_700_000_000.0
    for step_idx in range(3):
        out = ctrl.step(now=t + step_idx * 600.0)
        assert len(out) == 1
        assert out[0].capture == "photo_scheduled"
    assert cache_path.exists()

    # Эмулируем поток телеметрии: normal -> suspect -> alarm -> suspect в течение 60 с
    # Должна запуститься РОВНО ОДНА серия из 3 снимков
    t_burst = t + 1250.0
    assert not ctrl.on_telemetry(Telemetry(node="post-1", ts=int(t_burst), seq=1, edge_state=EdgeState.NORMAL), now=t_burst)
    assert ctrl.on_telemetry(Telemetry(node="post-1", ts=int(t_burst + 5), seq=2, edge_state=EdgeState.SUSPECT), now=t_burst + 5)
    assert not ctrl.on_telemetry(Telemetry(node="post-1", ts=int(t_burst + 10), seq=3, edge_state=EdgeState.ALARM), now=t_burst + 10)

    current_frame = shifted_frame
    burst_out = ctrl.step(now=t_burst + 5)
    assert len(burst_out) == 3
    assert all(f.capture == "photo_burst" for f in burst_out)
    assert all(f.dE > 5.0 for f in burst_out)
    assert sleeps == [2.0, 2.0]

    # Повторный suspect до истечения 60 с игнорируется
    assert not ctrl.on_telemetry(Telemetry(node="post-1", ts=int(t_burst + 30), seq=4, edge_state=EdgeState.SUSPECT), now=t_burst + 30)
    assert ctrl.step(now=t_burst + 30) == []

    # После перезапуска новый FeatureExtractor подхватывает базу из photo_baseline.json (burst-снимки её не испортили)
    ext_restarted = FeatureExtractor(
        rois=ROIS,
        node="post-1",
        baseline_frames=6,
        smooth_frames=1,
        baseline_rolling=True,
        baseline_cache_path=cache_path,
    )
    assert len(ext_restarted._lab_hist) == 3
    f_after_restart = ext_restarted.extract(shifted_frame, recv_ts=t_burst + 100.0, capture="photo_burst")
    assert f_after_restart.dE > 5.0


def test_photo_mode_input_dir_5_synthetic_frames(tmp_path):
    from datetime import datetime

    cfg = load_vision_config("configs/vision.yaml")
    cfg.mode = "photo"
    cfg.rois = dict(ROIS)
    cfg.baseline_photos = 6
    cfg.photo_baseline_path = str(tmp_path / "cache" / "photo_baseline.json")
    cfg_file = tmp_path / "vision.yaml"
    save_vision_config(cfg, cfg_file)

    in_dir = tmp_path / "photos"
    in_dir.mkdir()
    base_frame = _make_synthetic_frame(water_bgr=(150, 140, 120))
    shifted_frame = _make_synthetic_frame(water_bgr=(40, 120, 200))

    stamps = [
        ("20261127-100000", base_frame, ".jpg"),
        ("20261127-101000", base_frame, ".png"),
        ("20261127-102000", base_frame, ".jpg"),
        ("20261127-103000", base_frame, ".png"),
        ("20261127-104000", shifted_frame, ".jpg"),
    ]
    for stamp, img, ext_name in reversed(stamps):  # пишем в обратном порядке — должна сортировать по имени
        cv2.imwrite(str(in_dir / f"cam_{stamp}{ext_name}"), img)

    out_jsonl = tmp_path / "photo_out.jsonl"
    rc = vision_main(
        [
            "run",
            "--mode",
            "photo",
            "--input-dir",
            str(in_dir),
            "--config",
            str(cfg_file),
            "--out",
            str(out_jsonl),
        ]
    )
    assert rc == 0
    rows = [CameraFeatures.model_validate_json(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 5
    assert all(r.capture == "photo_scheduled" for r in rows)
    expected_ts = [datetime.strptime(s, "%Y%m%d-%H%M%S").timestamp() for s, _, _ in stamps]
    assert [r.recv_ts for r in rows] == pytest.approx(expected_ts)
    assert rows[-1].dE > 5.0


def test_preview_server_snapshot_and_mjpeg_stream_synthetic_frame():
    import urllib.request

    from riverml.vision.preview import PreviewServer, encode_jpeg

    frame = _make_synthetic_frame(water_bgr=(40, 120, 200))
    orig = frame.copy()

    with PreviewServer(
        host="127.0.0.1",
        port=0,
        fps=8.0,
        jpeg_quality=70,
        rois=ROIS,
        draw_roi=True,
    ) as srv:
        srv.update(frame)
        # Исходный массив кадра для расчёта признаков не изменяется
        assert np.array_equal(frame, orig)

        with urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/snapshot", timeout=3.0) as resp:
            assert resp.status == 200
            assert resp.headers.get_content_type() == "image/jpeg"
            snap_bytes = resp.read()

        assert snap_bytes.startswith(b"\xff\xd8")
        decoded = cv2.imdecode(np.frombuffer(snap_bytes, np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None
        assert decoded.shape == frame.shape
        # При draw_roi=True изображение отличается от чистого JPEG без оверлея ROI
        plain_jpeg = encode_jpeg(frame, quality=70, rois=ROIS, draw_roi=False)
        assert snap_bytes != plain_jpeg

        # Проверяем MJPEG /stream (multipart/x-mixed-replace) и декодируем первый кадр
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/stream", timeout=3.0) as stream:
            assert stream.status == 200
            ctype = stream.headers.get("Content-Type", "")
            assert "multipart/x-mixed-replace" in ctype
            assert "boundary=frame" in ctype

            boundary_line = stream.readline()
            assert boundary_line.strip() == b"--frame"
            headers = {}
            while True:
                line = stream.readline()
                if line in (b"\r\n", b"\n", b""):
                    break
                k, v = line.decode("ascii").split(":", 1)
                headers[k.strip().lower()] = v.strip()
            part_len = int(headers["content-length"])
            chunk = stream.read(part_len)
            assert chunk.startswith(b"\xff\xd8")
            part_img = cv2.imdecode(np.frombuffer(chunk, np.uint8), cv2.IMREAD_COLOR)
            assert part_img is not None
            assert part_img.shape == frame.shape


def test_vision_run_preview_cli_flags_and_single_camera_open(tmp_path):
    import socket
    import threading
    import time
    import urllib.request

    from riverml.vision.__main__ import PhotoController, build_parser

    parser = build_parser()
    defaults = parser.parse_args(["run"])
    assert defaults.preview_port == 8090
    assert defaults.preview_roi is False
    disabled = parser.parse_args(["run", "--preview-port", "0", "--preview-roi"])
    assert disabled.preview_port == 0
    assert disabled.preview_roi is True

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        free_port = int(s.getsockname()[1])

    cfg = load_vision_config("configs/vision.yaml")
    cfg.rois = dict(ROIS)
    cfg_file = tmp_path / "vision.yaml"
    save_vision_config(cfg, cfg_file)

    synth = _make_synthetic_frame(water_bgr=(60, 150, 190))
    open_calls = 0

    def _fake_read():
        time.sleep(0.15)
        return True, synth

    fake_cap = MagicMock()
    fake_cap.read.side_effect = _fake_read

    def _fake_open(*_args, **_kwargs):
        nonlocal open_calls
        open_calls += 1
        return fake_cap

    snap_result: dict[str, bytes] = {}
    stop_poll = threading.Event()

    def _poll_snapshot():
        deadline = time.monotonic() + 3.0
        while not stop_poll.is_set() and time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{free_port}/snapshot", timeout=0.5) as resp:
                    if resp.status == 200:
                        snap_result["bytes"] = resp.read()
                        return
            except Exception:
                time.sleep(0.03)

    t = threading.Thread(target=_poll_snapshot, daemon=True)
    t.start()
    try:
        with patch("riverml.vision.__main__.open_camera", side_effect=_fake_open):
            rc = vision_main(
                [
                    "run",
                    "--config",
                    str(cfg_file),
                    "--frames-dir",
                    str(tmp_path / "frames"),
                    "--out",
                    str(tmp_path / "out.jsonl"),
                    "--interval",
                    "0.0",
                    "--max-frames",
                    "4",
                    "--preview-port",
                    str(free_port),
                    "--preview-roi",
                ]
            )
    finally:
        stop_poll.set()
        t.join(timeout=2.0)

    assert rc == 0
    assert open_calls == 1
    assert "bytes" in snap_result
    img = cv2.imdecode(np.frombuffer(snap_result["bytes"], np.uint8), cv2.IMREAD_COLOR)
    assert img is not None and img.shape == synth.shape

    # В photo-режиме контроллер тоже пробрасывает захваченный кадр в on_frame для /stream
    seen_frames: list[np.ndarray] = []
    ext = FeatureExtractor(rois=ROIS, baseline_frames=2, smooth_frames=1)
    ctrl = PhotoController(
        ext,
        photo_interval_s=600.0,
        capture_fn=lambda: synth,
        on_frame=seen_frames.append,
        save_frames=False,
    )
    ctrl.step(now=1000.0)
    assert len(seen_frames) == 1
    assert seen_frames[0] is synth
