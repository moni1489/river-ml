# river-ml

ML-часть поста мониторинга малых рек (HACK.OS 2.0). Основной репо получает от нас только JSON:
MQTT `water/<node>/event` и файлы в `exports/`. Контракты — `src/riverml/schemas.py`,
JSON Schema — `make schemas` → `schemas/`.

## Старт
```bash
make setup        # uv sync
make download     # GECCO 2017–2019 (Zenodo) + HydroShare → data/external/
make inspect      # колонки скачанного (нужно для загрузчика HydroShare)
make tune         # MAD-детектор на GECCO 2019 → exports/detector_params.json + tune_*.png
make test
```

## Запись своих сессий
```bash
make record                         # MQTT → data/sessions/<время>/
make label-start CLS=acid CONC=2    # в другом терминале, когда льёте вещество
make label-stop
```

## Что есть
| Модуль | Что делает |
|---|---|
| `schemas.py` | Контракты telemetry / camera / event.v1 / detector_params |
| `datasets/download.py` | Загрузка через Zenodo API и HydroShare API |
| `datasets/load.py` | GECCO → единый формат `ts, ph, ec, t_water, turb, label` |
| `detect/mad.py` | Эталон детектора ESP32: медиана + MAD, eps, consec, заморозка базы |
| `detect/evaluate.py` | Событийные метрики (recall, FA/час, задержка), сетка k×consec, график |
| `alarm/levels.py` | Автомат 🟢🟡🟠🔴 с гистерезисом и поправкой на смыв |
| `io/record.py` | Запись MQTT → jsonl с recv_ts, разметка сессий |

## Важно
- `eps` в `detector_params.json`, подобранный на GECCO, — в их единицах. В прошивку переносить **k и consec**,
  eps — из `configs/detector.yaml` (наши единицы) или `make tune` на нашей записи чистой воды с `--config-eps`.
- GECCO — питьевая вода, шаг 1 мин. Задержка в `median_latency_samples` — в замерах.
