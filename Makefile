PY      ?= uv run python
RIVERML ?= uv run riverml
SESSION ?= $(shell date +%Y%m%d-%H%M)

.PHONY: setup download inspect tune schemas record label-start label-stop test

setup:            ## зависимости
	uv sync --extra dev

download:         ## GECCO 2017-2019 + HydroShare в data/external/
	$(RIVERML) download --out data/external

inspect:          ## колонки и размеры скачанных CSV
	$(RIVERML) inspect data/external

tune:             ## подбор k/consec MAD-детектора на GECCO → exports/
	$(RIVERML) tune --dataset gecco2019 --out exports

schemas:          ## JSON Schema контрактов → schemas/
	$(RIVERML) schemas --out schemas

record:           ## MQTT → data/sessions/$(SESSION)/
	$(RIVERML) record --session $(SESSION)

label-start:      ## make label-start CLS=acid CONC=2
	$(RIVERML) label start --cls $(CLS) --conc $(CONC)

label-stop:
	$(RIVERML) label stop

test:
	uv run pytest -q
