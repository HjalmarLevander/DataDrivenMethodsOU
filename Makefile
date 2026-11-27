PY ?= python
all: data replicate extend stage2
data:
	$(PY) scripts/01_get_data.py
	$(PY) scripts/02_build_dataset.py
replicate:
	$(PY) scripts/03_replicate.py
extend:
	$(PY) scripts/04_extend.py
stage2:
	$(PY) scripts/05_stage2.py
test:
	$(PY) -m pytest -q
clean:
	rm -rf results/replication/*/* results/extension/*/* results/stage2/*
.PHONY: all data replicate extend stage2 test clean
