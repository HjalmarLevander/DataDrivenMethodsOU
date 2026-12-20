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

START ?= 2018
END ?= 2025
LEV ?= 40
sim:
	$(PY) -m project.futures.engine --start $(START) --end $(END) --lev $(LEV)

clean:
	rm -rf results/replication/tables/* results/replication/figures/* results/extension/tables/* results/extension/figures/*

clean-runs:
	rm -rf results/extension/runs

.PHONY: all data replicate extend test sim clean clean-runs
