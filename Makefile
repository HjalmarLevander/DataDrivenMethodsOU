PY ?= python
PERIOD ?= dev

# Full primary workflow needs licensed inputs and a substantial H1 computation.
# The unresolved holdout is never opened by this target.
all: data
	$(MAKE) replicate PY="$(PY)"
	$(MAKE) calibrate PY="$(PY)"
	$(MAKE) validate PY="$(PY)"
	$(MAKE) evaluate PY="$(PY)" PERIOD=val
	$(MAKE) report PY="$(PY)"

data:
	$(PY) scripts/01_get_data.py
	$(PY) scripts/02_build_dataset.py

replicate:
	$(PY) scripts/03_replicate.py

extend: smoke

smoke:
	$(PY) scripts/04_extend.py --stage smoke

calibrate:
	$(PY) scripts/04_extend.py --stage calibrate

validate:
	$(PY) scripts/04_extend.py --stage validate

evaluate:
	$(PY) scripts/04_extend.py --stage evaluate --period $(PERIOD)

report:
	$(PY) -c "from project.evaluation import evidence_report; evidence_report()"

test:
	$(PY) -m pytest -q

.PHONY: all data replicate extend smoke calibrate validate evaluate report test
