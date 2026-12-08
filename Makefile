PY := .venv/bin/python
WORKERS ?= 4
THREADS ?= 2

# Its confidence comes from models/acne04_yolo.json, read by pipeline/analyse.py.
ACNE04 := $(if $(wildcard models/acne04_yolo.pt),WEIGHTS_PATH=models/acne04_yolo.pt)
STANDIN := $(if $(wildcard models/head_a.pt),,WEIGHTS_PATH=models/standin.pt CONFIDENCE=0.25)
DETECTOR := $(or $(ACNE04),$(STANDIN))

.PHONY: venv test lint gpu models demo api app share tunnel benchmark

venv:
	python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .

gpu:
	$(PY) scripts/check_gpu.py

models:
	$(PY) scripts/fetch_models.py

demo:
	PYTHONPATH=. $(PY) demo/app.py

api:
	PYTHONPATH=. OMP_NUM_THREADS=$(THREADS) MKL_NUM_THREADS=$(THREADS) \
	OPENBLAS_NUM_THREADS=$(THREADS) $(ACNE04) $(PY) -m uvicorn api.main:app \
	--host 127.0.0.1 --port 8000 --workers $(WORKERS)

app:
	PYTHONPATH=. OMP_NUM_THREADS=$(THREADS) $(DETECTOR) \
	$(PY) -m uvicorn api.main:app --host 127.0.0.1 --port 8000

benchmark:
	PYTHONPATH=. $(DETECTOR) $(PY) -m evaluation.benchmark

share:
	SHARE=1 PYTHONPATH=. $(PY) demo/app.py

tunnel:
	./scripts/tunnel.sh
