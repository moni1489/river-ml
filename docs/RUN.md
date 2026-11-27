# Локальный запуск стенда `river-ml` (Windows, без внешних сервисов)

Вся инфраструктура работает локально через `uv` и встроенный MQTT-брокер `amqtt`.

## Порядок запуска (каждый шаг в отдельном окне PowerShell)

### 1. Встроенный MQTT-брокер
Слушает `0.0.0.0:1883` и при старте печатает локальный IP ноутбука в Wi-Fi (его нужно указать в прошивке ESP32, если она подключается по Wi-Fi):
```powershell
uv run python -m riverml.infra.broker --port 1883
```

### 2. Онлайн-сервис аналитики (`riverml.service`)
Подписывается на `water/+/telemetry` и `water/+/camera`, публикует тревоги в `water/<node>/event` и пишет `data/events.jsonl`:
```powershell
uv run python -m riverml.service --host localhost --port 1883
```

### 3. Источник телеметрии (выберите один вариант)

- **Вариант А — эмулятор ESP32 (`fake_post`)** для проверки без железа (публикует 1 Гц, сброс `acid` через 60 с):
  ```powershell
  uv run python -m riverml.infra.fake_post --host localhost --event acid --at 60
  ```
  Доступные типы сбросов: `--event acid|alkali|salt|warm`.

- **Вариант Б — реальный ESP32 по USB-Serial (`serial_bridge`)**, если Wi-Fi на плате не используется:
  ```powershell
  uv run python -m riverml.infra.serial_bridge --list
  uv run python -m riverml.infra.serial_bridge --port COM5 --baud 115200 --host localhost
  ```

### 4. Камера (`vision`, опционально)
```powershell
uv run python -m riverml.vision run --host localhost --out data/camera.jsonl
```
*(Для энергоэффективного фото-режима добавьте `--mode photo` или выставьте `mode: photo` в `configs/vision.yaml`.)*

---

## Быстрая проверка одной командой

Проверить, что события реально приходят в топик `water/post-1/event`:
```powershell
uv run python -m riverml.infra.watch --topic water/post-1/event
```
(Для автоматической проверки и выхода после первого события добавьте `--count 1`.)
