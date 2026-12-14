PY ?= python
all: data replicate extend
data:
	$(PY) scripts/01_get_data.py
	$(PY) scripts/02_build_dataset.py
replicate:
	$(PY) scripts/03_replicate.py
extend:
	$(PY) scripts/04_extend.py
test:
	$(PY) -m pytest -q
clean:
	rm -rf results/replication/*/* results/extension/*/*
.PHONY: all data replicate extend test clean
