"""Анализ пары фотографий реки «до / после» загрязнения (ROI воды, ΔE76, муть, график)."""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import yaml

from riverml.models.classifier import load_classifier, predict_proba
from riverml.models.rules import RuleConfig
from riverml.vision.capture import RoiBox
from riverml.vision.features import bgr_to_cielab, crop_roi, delta_e76

DEFAULT_ROIS_PATH = Path("data/river_photos/rois.yaml")
DEFAULT_RULES_PATH = Path("configs/rules.yaml")
DEFAULT_SOURCES_PATH = Path("data/river_photos/sources.txt")
DEFAULT_CLASSIFIER_PATH = Path("exports/models/classifier.pkl")


@dataclass(frozen=True)
class WaterMetrics:
    """Метрики воды в выбранной области (ROI)."""

    roi: tuple[int, int, int, int]
    L: float
    a: float
    b: float
    chroma: float
    texture: float
    foam_frac: float = 0.0


@dataclass(frozen=True)
class PairAnalysis:
    """Результат сравнения фотографий реки «до» и «после»."""

    before_path: str
    after_path: str
    white_balance: bool
    before: WaterMetrics
    after: WaterMetrics
    dE: float
    delta_L: float
    delta_chroma: float
    delta_texture: float
    texture_drop_rel: float
    chroma_drop_rel: float
    turbid_score: float
    turbid_indicator: bool
    changed: bool
    event_type: str
    de_threshold: float
    turbid_threshold: float
    classifier_model: str | None = None
    classifier_pred: str | None = None
    classifier_proba: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_gray_world(frame: np.ndarray) -> np.ndarray:
    """Нормировка освещения Gray-World по всему кадру (выравнивание средних каналов BGR)."""
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"Ожидается 3-канальное BGR-изображение, получено shape={frame.shape}")
    mean_bgr = frame.reshape(-1, 3).astype(np.float64).mean(axis=0)
    target = float(mean_bgr.mean())
    gain = target / np.maximum(mean_bgr, 1e-6)
    scaled = frame.astype(np.float64) * gain.reshape(1, 1, 3)
    return np.clip(scaled, 0.0, 255.0).astype(np.uint8)


def _largest_box_in_mask(mask: np.ndarray) -> RoiBox:
    """Возвращает крупный прямоугольник целиком внутри бинарной маски (на базе distanceTransform)."""
    h_img, w_img = mask.shape[:2]
    if bool(mask.all()):
        return (0, 0, w_img, h_img)

    # Нулевая рамка в 1 px гарантирует конечную дистанцию до границы
    padded = np.pad(mask.astype(np.uint8), 1, mode="constant", constant_values=0)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    max_r = float(dist.max())
    if not math.isfinite(max_r) or max_r <= 2.0:
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return (0, 0, w_img, h_img)
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        return (x1, y1, max(1, x2 - x1 + 1), max(1, y2 - y1 + 1))

    cy_raw, cx_raw = np.unravel_index(int(np.argmax(dist)), dist.shape)
    cy, cx = int(cy_raw), int(cx_raw)
    # Ищем максимальный вписанный прямоугольник вокруг центра максимального вписанного круга
    r_int = max(2, min(max(h_img, w_img), int(0.75 * max_r)))
    x1 = max(0, cx - r_int)
    x2 = min(w_img - 1, cx + r_int)
    y1 = max(0, cy - r_int)
    y2 = min(h_img - 1, cy + r_int)

    # Расширяем по горизонтали и вертикали, пока весь прямоугольник остаётся внутри маски
    while x1 > 0 and bool(mask[y1 : y2 + 1, x1 - 1].all()):
        x1 -= 1
    while x2 < w_img - 1 and bool(mask[y1 : y2 + 1, x2 + 1].all()):
        x2 += 1
    while y1 > 0 and bool(mask[y1 - 1, x1 : x2 + 1].all()):
        y1 -= 1
    while y2 < h_img - 1 and bool(mask[y2 + 1, x1 : x2 + 1].all()):
        y2 += 1

    return (int(x1), int(y1), max(1, int(x2 - x1 + 1)), max(1, int(y2 - y1 + 1)))


def auto_water_roi(frame: np.ndarray) -> RoiBox:
    """Автоматически находит крупную однородную область воды в нижней части кадра."""
    h_img, w_img = frame.shape[:2]
    if h_img < 20 or w_img < 20:
        return (0, 0, w_img, h_img)

    scale = min(1.0, 400.0 / float(max(h_img, w_img)))
    sw = max(24, int(round(w_img * scale)))
    sh = max(24, int(round(h_img * scale)))
    small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)

    y_start = int(0.45 * sh)
    roi_band = small[y_start:, :]
    rh, rw = roi_band.shape[:2]

    lab_f = cv2.cvtColor(roi_band, cv2.COLOR_BGR2Lab).astype(np.float32)
    lab_s = cv2.GaussianBlur(lab_f, (9, 9), 0)
    gray = cv2.cvtColor(roi_band, cv2.COLOR_BGR2GRAY)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    tex_map = cv2.GaussianBlur(lap, (11, 11), 0)

    # Подавляем участки с очень высокой текстурой растительности/камней
    tex_cap = max(float(np.percentile(tex_map, 75)) * 1.15, 18.0)

    best_score = -1.0
    best_mask: np.ndarray | None = None

    for fy in (0.20, 0.40, 0.60, 0.78):
        sy = min(rh - 1, max(0, int(fy * rh)))
        for fx in (0.22, 0.38, 0.50, 0.62, 0.78):
            sx = min(rw - 1, max(0, int(fx * rw)))
            seed_L, seed_a, seed_b = lab_s[sy, sx]
            seed_tex = float(tex_map[sy, sx])
            if seed_tex > tex_cap:
                continue

            # Исключаем ярко-зелёную траву (сильно отрицательный a* при высокой текстуре)
            if (seed_a - 128.0) < -14.0 and seed_tex > 12.0:
                continue

            dist_lab = np.sqrt(
                ((lab_s[..., 0] - seed_L) * (100.0 / 255.0)) ** 2
                + (lab_s[..., 1] - seed_a) ** 2
                + (lab_s[..., 2] - seed_b) ** 2
            )
            cand = (dist_lab <= 14.0) & (tex_map <= max(tex_cap, seed_tex * 1.6 + 4.0))
            if not cand[sy, sx]:
                continue

            n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
            if n_lbl <= 1:
                continue
            comp_id = int(labels[sy, sx])
            if comp_id == 0:
                continue
            area = int(stats[comp_id, cv2.CC_STAT_AREA])
            if area < int(0.03 * rw * rh):
                continue

            comp_mask = labels == comp_id
            # Штрафуем за высокую внутреннюю неоднородность и поощряем крупные гладкие пятна
            comp_tex = float(tex_map[comp_mask].mean())
            comp_std_l = float(lab_s[..., 0][comp_mask].std())
            dist_center = 1.0 - 0.35 * abs(fx - 0.5)
            score = (area / float(rw * rh)) * dist_center / (1.0 + 0.04 * comp_tex + 0.05 * comp_std_l)
            if score > best_score:
                best_score = score
                best_mask = comp_mask

    if best_mask is None:
        return (int(0.25 * w_img), int(0.55 * h_img), max(1, int(0.50 * w_img)), max(1, int(0.30 * h_img)))

    bx, by, bw, bh = _largest_box_in_mask(best_mask)
    x = max(0, int(round(bx / scale)))
    y = max(0, int(round((y_start + by) / scale)))
    w = min(w_img - x, max(8, int(round(bw / scale))))
    h = min(h_img - y, max(8, int(round(bh / scale))))
    return (x, y, w, h)


def select_manual_roi(frame: np.ndarray, window_title: str) -> RoiBox:
    """Интерактивный выбор ROI пользователем через cv2.selectROI."""
    h_img, w_img = frame.shape[:2]
    scale = min(1.0, 1100.0 / float(max(h_img, w_img)))
    disp = cv2.resize(frame, (int(w_img * scale), int(h_img * scale))) if scale < 1.0 else frame
    x, y, w, h = cv2.selectROI(window_title, disp, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow(window_title)
    if w <= 0 or h <= 0:
        raise RuntimeError(f"Выбор ROI отменён ({window_title})")
    rx = max(0, int(round(x / scale)))
    ry = max(0, int(round(y / scale)))
    rw = min(w_img - rx, max(1, int(round(w / scale))))
    rh = min(h_img - ry, max(1, int(round(h / scale))))
    return (rx, ry, rw, rh)


def _parse_roi_val(raw: object) -> RoiBox:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError(f"ROI должен быть [x, y, w, h], получено: {raw!r}")
    x, y, w, h = (int(v) for v in raw)
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        raise ValueError(f"Некорректные координаты ROI: {(x, y, w, h)}")
    return (x, y, w, h)


def load_pair_rois(path: Path | str) -> dict[str, dict[str, RoiBox]]:
    """Читает сохранённые ROI пар из YAML."""
    p = Path(path)
    if not p.exists():
        return {}
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, RoiBox]] = {}
    for pair_key, entry in raw.items():
        if isinstance(entry, dict) and "before" in entry and "after" in entry:
            out[str(pair_key)] = {
                "before": _parse_roi_val(entry["before"]),
                "after": _parse_roi_val(entry["after"]),
            }
    return out


def save_pair_rois(path: Path | str, data: dict[str, dict[str, RoiBox]]) -> None:
    """Сохраняет ROI пар в YAML."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    serializable = {
        k: {"before": [int(v) for v in val["before"]], "after": [int(v) for v in val["after"]]}
        for k, val in data.items()
    }
    p.write_text(yaml.safe_dump(serializable, sort_keys=False, allow_unicode=True), encoding="utf-8")


def compute_water_metrics(frame: np.ndarray, roi: RoiBox, *, wb: bool = True) -> WaterMetrics:
    """Вычисляет средние Lab, chroma, foam_frac и текстуру (std лапласиана) в ROI воды."""
    img = normalize_gray_world(frame) if wb else frame
    patch = crop_roi(img, roi, "water")
    L_arr, a_arr, b_arr = bgr_to_cielab(patch)
    L_m = float(L_arr.mean())
    a_m = float(a_arr.mean())
    b_m = float(b_arr.mean())
    chroma = float(math.hypot(a_m, b_m))
    foam_frac = float(np.mean((L_arr > 90.0) & (np.hypot(a_arr, b_arr) < 10.0)))

    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    texture = float(cv2.Laplacian(gray, cv2.CV_64F).std())
    return WaterMetrics(
        roi=(int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])),
        L=L_m,
        a=a_m,
        b=b_m,
        chroma=chroma,
        texture=texture,
        foam_frac=foam_frac,
    )


def build_pair_window_feature_dict(
    before: WaterMetrics,
    after: WaterMetrics,
    *,
    dE: float,
    turbid_score: float,
) -> dict[str, float]:
    """Собирает вектор признаков 60 с окна для `predict_proba` (датчиковые Δ = 0, только камера)."""
    delta_foam = max(0.0, after.foam_frac - before.foam_frac)
    return {
        "delta_ph": 0.0,
        "delta_ec25": 0.0,
        "delta_t_water": 0.0,
        "slope_ph": 0.0,
        "slope_ec25": 0.0,
        "slope_t_water": 0.0,
        "max_abs_delta_ph": 0.0,
        "max_abs_delta_ec25": 0.0,
        "max_abs_delta_t_water": 0.0,
        "baseline_ph": float("nan"),
        "baseline_ec25": float("nan"),
        "baseline_t_water": float("nan"),
        "rel_delta_ec25": 0.0,
        "rel_max_abs_delta_ec25": 0.0,
        "rel_slope_ec25": 0.0,
        "baseline_dE": 0.0,
        "baseline_turbidity": 0.0,
        "baseline_foam_frac": float(before.foam_frac),
        "delta_dE": float(dE),
        "slope_dE": float(dE) / 60.0,
        "max_abs_delta_dE": float(abs(dE)),
        "current_dE": float(dE),
        "delta_turbidity": float(turbid_score),
        "slope_turbidity": float(turbid_score) / 60.0,
        "max_abs_delta_turbidity": float(abs(turbid_score)),
        "current_turbidity": float(turbid_score),
        "delta_foam_frac": float(delta_foam),
        "slope_foam_frac": float(delta_foam) / 60.0,
        "max_abs_delta_foam_frac": float(abs(delta_foam)),
        "current_foam_frac": float(after.foam_frac),
    }


def classify_pair_with_model(
    before: WaterMetrics,
    after: WaterMetrics,
    *,
    dE: float,
    turbid_score: float,
    model_path: Path | str = DEFAULT_CLASSIFIER_PATH,
) -> tuple[str | None, str | None, dict[str, float] | None]:
    """Прогоняет сохранённый классификатор по камерным Δ («после − до»), датчиковые Δ = 0."""
    mp = Path(model_path)
    if not mp.exists():
        return None, None, None
    model = load_classifier(mp)
    feat_dict = build_pair_window_feature_dict(before, after, dE=dE, turbid_score=turbid_score)
    raw_proba = predict_proba(feat_dict, model)
    proba = {et.value: float(p) for et, p in raw_proba.items()}
    best_cls = max(proba, key=lambda k: proba[k])
    model_ver = str(model.get("model_version") or model.get("model_name") or "classifier")
    return model_ver, best_cls, proba


def _clamp_roi(roi: RoiBox, shape: tuple[int, ...]) -> RoiBox:
    h_img, w_img = shape[:2]
    x, y, w, h = (int(v) for v in roi)
    x = max(0, min(x, w_img - 1))
    y = max(0, min(y, h_img - 1))
    w = max(1, min(w, w_img - x))
    h = max(1, min(h, h_img - y))
    return (x, y, w, h)


def analyze_pair(
    before_path: Path | str,
    after_path: Path | str,
    *,
    before_roi: RoiBox | None = None,
    after_roi: RoiBox | None = None,
    wb: bool = True,
    rules_path: Path | str = DEFAULT_RULES_PATH,
    rois_path: Path | str | None = DEFAULT_ROIS_PATH,
    classifier_path: Path | str | None = DEFAULT_CLASSIFIER_PATH,
    pair_name: str | None = None,
    manual: bool = False,
) -> tuple[PairAnalysis, np.ndarray, np.ndarray]:
    """Сравнивает фото реки до/после и классифицирует изменение по configs/rules.yaml."""
    bp = Path(before_path)
    ap = Path(after_path)
    img_before = cv2.imread(str(bp))
    if img_before is None:
        raise FileNotFoundError(f"Не удалось прочитать изображение 'до': {bp}")
    img_after = cv2.imread(str(ap))
    if img_after is None:
        raise FileNotFoundError(f"Не удалось прочитать изображение 'после': {ap}")

    key = pair_name or bp.stem.replace("_before", "")
    saved = load_pair_rois(rois_path) if rois_path is not None else {}

    if manual:
        roi_b = select_manual_roi(img_before, f"Before water ROI: {bp.name}")
        roi_a = select_manual_roi(img_after, f"After water ROI: {ap.name}")
    else:
        entry = saved.get(key, {})
        roi_b = before_roi if before_roi is not None else entry.get("before") or auto_water_roi(img_before)
        roi_a = after_roi if after_roi is not None else entry.get("after") or auto_water_roi(img_after)

    roi_b = _clamp_roi(roi_b, img_before.shape)
    roi_a = _clamp_roi(roi_a, img_after.shape)

    if rois_path is not None and (manual or key not in saved or before_roi is not None or after_roi is not None):
        saved[key] = {"before": roi_b, "after": roi_a}
        save_pair_rois(rois_path, saved)

    m_before = compute_water_metrics(img_before, roi_b, wb=wb)
    m_after = compute_water_metrics(img_after, roi_a, wb=wb)

    rules = RuleConfig.from_yaml(rules_path) if Path(rules_path).exists() else RuleConfig()

    dE = delta_e76((m_after.L, m_after.a, m_after.b), (m_before.L, m_before.a, m_before.b))
    delta_L = m_after.L - m_before.L
    delta_chroma = m_after.chroma - m_before.chroma
    delta_texture = m_after.texture - m_before.texture

    tex_drop_rel = (m_before.texture - m_after.texture) / max(m_before.texture, 1e-6)
    chroma_drop_rel = (m_before.chroma - m_after.chroma) / max(m_before.chroma, 1e-6)
    turbid_score = float(max(0.0, tex_drop_rel)) if (delta_L > 0.0 and delta_chroma < 0.0 and delta_texture < 0.0) else 0.0
    turbid_indicator = bool(
        delta_L > 2.0
        and delta_chroma < 0.0
        and delta_texture < 0.0
        and tex_drop_rel > rules.turbid_delta_turbidity_min
    )

    if turbid_indicator:
        event_type = "turbid"
        changed = True
    elif dE > rules.color_de_min:
        event_type = "color"
        changed = True
    else:
        event_type = "normal"
        changed = False

    clf_ver, clf_pred, clf_proba = (
        classify_pair_with_model(
            m_before,
            m_after,
            dE=float(dE),
            turbid_score=float(turbid_score),
            model_path=classifier_path,
        )
        if classifier_path is not None
        else (None, None, None)
    )

    analysis = PairAnalysis(
        before_path=bp.as_posix(),
        after_path=ap.as_posix(),
        white_balance=bool(wb),
        before=m_before,
        after=m_after,
        dE=float(dE),
        delta_L=float(delta_L),
        delta_chroma=float(delta_chroma),
        delta_texture=float(delta_texture),
        texture_drop_rel=float(tex_drop_rel),
        chroma_drop_rel=float(chroma_drop_rel),
        turbid_score=float(turbid_score),
        turbid_indicator=turbid_indicator,
        changed=changed,
        event_type=event_type,
        de_threshold=float(rules.color_de_min),
        turbid_threshold=float(rules.turbid_delta_turbidity_min),
        classifier_model=clf_ver,
        classifier_pred=clf_pred,
        classifier_proba=clf_proba,
    )
    return analysis, img_before, img_after


def render_pair_figure(
    before_bgr: np.ndarray,
    after_bgr: np.ndarray,
    analysis: PairAnalysis,
    out_path: Path | str,
    *,
    title: str = "Сравнение состояния реки «до / после»",
    footer: str = "",
) -> Path:
    """Строит PNG 1600x900: два фото рядом, рамки ROI, плашка ΔE и тип, источник и лицензия внизу."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 9), dpi=100)
    fig.patch.set_facecolor("#ffffff")

    panels = [
        (axes[0], before_bgr, analysis.before, "ДО (норма)", "#1f77b4"),
        (axes[1], after_bgr, analysis.after, "ПОСЛЕ", "#d62728"),
    ]
    for ax, img_bgr, met, subtitle, box_color in panels:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h_img, w_img = rgb.shape[:2]
        ax.imshow(rgb)
        rx, ry, rw, rh = met.roi
        rect = patches.Rectangle((rx, ry), rw, rh, linewidth=3.0, edgecolor=box_color, facecolor="none")
        ax.add_patch(rect)
        label_x = min(float(rx), float(w_img) * 0.12)
        label_y = max(24.0, float(ry) - 10.0)
        ax.text(
            label_x,
            label_y,
            f"ROI воды (L={met.L:.1f}, C={met.chroma:.1f}, tex={met.texture:.1f})",
            color="#ffffff",
            fontsize=9.5,
            fontweight="bold",
            clip_on=True,
            bbox=dict(boxstyle="round,pad=0.25", facecolor=box_color, edgecolor="none", alpha=0.88),
        )
        ax.set_title(subtitle, fontsize=15, fontweight="bold", pad=10)
        ax.axis("off")

    status_ru = "есть изменение" if analysis.changed else "без существенных изменений"
    wb_str = "Gray-World WB" if analysis.white_balance else "без WB"
    ml_part = ""
    if analysis.classifier_pred and analysis.classifier_proba:
        p_top = analysis.classifier_proba.get(analysis.classifier_pred, 0.0)
        ml_part = f"  |  ML(камера): {analysis.classifier_pred} ({p_top:.2f})"
    badge = (
        f"ΔE = {analysis.dE:.1f}  |  пороги: {analysis.event_type} ({status_ru}){ml_part}\n"
        f"ΔL = {analysis.delta_L:+.1f}, Δchroma = {analysis.delta_chroma:+.1f}, "
        f"Δtex = {analysis.delta_texture:+.1f}  [{wb_str}]"
    )
    fig.suptitle(title, fontsize=19, fontweight="bold", y=0.968)
    fig.text(
        0.5,
        0.896,
        badge,
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#111827",
        linespacing=1.32,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#eef2ff", edgecolor="#4f46e5", linewidth=1.4),
    )

    if footer:
        fig.text(0.5, 0.015, footer, ha="center", va="bottom", fontsize=8.8, color="#475569", linespacing=1.35)

    fig.subplots_adjust(left=0.02, right=0.98, top=0.85, bottom=0.09, wspace=0.05)
    fig.savefig(p, dpi=100)
    plt.close(fig)
    return p


def generate_defense_pairs(
    photos_dir: Path | str = Path("data/river_photos"),
    *,
    rois_path: Path | str = DEFAULT_ROIS_PATH,
    rules_path: Path | str = DEFAULT_RULES_PATH,
    out_dir: Path | str = Path("exports/defense"),
    out_json: Path | str = Path("exports/pair.json"),
    wb: bool = True,
) -> dict[str, Any]:
    """Прогоняет пары animas и turbid из data/river_photos, сохраняет PNG и exports/pair.json."""
    pdir = Path(photos_dir)
    odir = Path(out_dir)
    specs = [
        (
            "animas",
            pdir / "animas_before.jpg",
            pdir / "animas_after.jpg",
            odir / "pair_animas.png",
            "Река Анимас (Колорадо, США): сброс Gold King Mine (август 2015)",
            (
                "До: Mike McBey (CC BY 2.0, commons.wikimedia.org/wiki/File:Animas_River,_Colorado_(48402148776).jpg)\n"
                "После: Riverhugger (CC BY-SA 4.0, commons.wikimedia.org/wiki/File:Animas_River_spill_2015-08-06.JPG)"
            ),
        ),
        (
            "turbid",
            pdir / "turbid_before.jpg",
            pdir / "turbid_after.jpg",
            odir / "pair_turbid.png",
            "Река Северн у Английского моста (Шрусбери): норма vs паводок",
            (
                "До: David Smith (CC BY-SA 2.0, commons.wikimedia.org/wiki/File:English_Bridge_over_River_Severn,_Shrewsbury_-_geograph.org.uk_-_4492515.jpg)\n"
                "После: Dave Croker (CC BY-SA 2.0, commons.wikimedia.org/wiki/File:High_water_at_the_English_Bridge,_Shrewsbury_(geograph_7682828).jpg)"
            ),
        ),
    ]
    results: dict[str, Any] = {
        "sources_file": (pdir / "sources.txt").as_posix(),
        "classifier_note": "классификатор обучен на данных поста; на фото датчики отсутствуют, поэтому используется только камерная часть",
        "pairs": {},
    }
    for key, bpath, apath, png_out, title, footer in specs:
        analysis, img_b, img_a = analyze_pair(
            bpath,
            apath,
            wb=wb,
            rules_path=rules_path,
            rois_path=rois_path,
            pair_name=key,
        )
        render_pair_figure(img_b, img_a, analysis, png_out, title=title, footer=footer)
        results["pairs"][key] = analysis.to_dict()

    jp = Path(out_json)
    jp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return results


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m riverml.vision.pair",
        description="Анализ пары фотографий реки «до / после» (ROI воды, ΔE76, индикатор мути)",
    )
    ap.add_argument("--before", default=None, help="Путь к фото «до»")
    ap.add_argument("--after", default=None, help="Путь к фото «после»")
    ap.add_argument("--defense", action="store_true", help="Построить обе пары для защиты (pair_animas, pair_turbid, pair.json)")
    ap.add_argument("--pair-name", default=None, help="Имя пары для ключа в rois.yaml")
    ap.add_argument("--rois", default=str(DEFAULT_ROIS_PATH), help="YAML с ROI для пар")
    ap.add_argument("--rules", default=str(DEFAULT_RULES_PATH), help="Конфиг порогов rules.yaml")
    ap.add_argument("--manual", action="store_true", help="Выделить ROI вручную через cv2.selectROI")
    ap.add_argument("--no-wb", action="store_true", help="Отключить Gray-World нормировку освещения")
    ap.add_argument("--out-png", default=None, help="Путь для сохранения сравнительного PNG")
    ap.add_argument("--out-json", default=None, help="Путь для сохранения результата JSON")
    ap.add_argument("--title", default=None, help="Заголовок графика")
    ap.add_argument("--footer", default="", help="Подпись источников/лицензий внизу графика")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.defense:
        payload = generate_defense_pairs(
            rois_path=args.rois,
            rules_path=args.rules,
            wb=not args.no_wb,
        )
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    if not args.before or not args.after:
        print("Ошибка: укажите --before и --after (либо --defense).", file=sys.stderr)
        return 2

    analysis, img_b, img_a = analyze_pair(
        args.before,
        args.after,
        wb=not args.no_wb,
        rules_path=args.rules,
        rois_path=args.rois,
        pair_name=args.pair_name,
        manual=args.manual,
    )

    if args.out_png:
        title = args.title or f"Анализ пары «до / после»: {Path(args.before).stem}"
        render_pair_figure(img_b, img_a, analysis, args.out_png, title=title, footer=args.footer)

    payload = analysis.to_dict()
    if args.out_json:
        jp = Path(args.out_json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
