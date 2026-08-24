PY := .venv/bin/python

.PHONY: all ingest tidy analyse figures report runs clean-venv setup help

help:
	@echo "make setup    - create .venv and install dependencies"
	@echo "make all      - run the whole pipeline into a new results/run_<timestamp>/"
	@echo "make ingest | tidy | analyse | figures | report  - run one stage on the latest run"
	@echo "make runs     - list previous runs"

setup:
	python3 -m venv .venv && $(PY) -m pip install -q --upgrade pip && \
	$(PY) -m pip install -q -r requirements.txt

all:      ; $(PY) run_pipeline.py all
ingest:   ; $(PY) run_pipeline.py ingest
tidy:     ; $(PY) run_pipeline.py tidy
analyse:  ; $(PY) run_pipeline.py analyse
figures:  ; $(PY) run_pipeline.py figures
report:   ; $(PY) run_pipeline.py report
runs:     ; $(PY) run_pipeline.py runs
