PY ?= python
all: data replicate extend
data:
	$(PY) scripts/01_get_data.py
	$(PY) scripts/02_build_dataset.py
replicate:
	$(PY) scripts/03_replicate.py
extend:
	$(PY) scripts/04_extend.py
oos:
	$(PY) scripts/04_extend.py P oos
reselect:
	$(PY) scripts/05_reselect.py oos
clean-runs:
	rm -rf results/extension/runs
START ?= 2011
END ?= 2017
sim:
	$(PY) -m project.futures.engine --start $(START) --end $(END)
test:
	$(PY) -m pytest -q
clean:
	rm -rf results/replication/*/* results/extension/*/*
.PHONY: all data replicate extend oos reselect sim test clean clean-runs
