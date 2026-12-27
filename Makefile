# LeafScan command entry point.
# Every README number will map to one target here (QR-08).

VENV   ?= .venv
PY     := $(VENV)/bin/python
UVPIP  := uv pip
IDX    := --index-strategy unsafe-best-match

.PHONY: help setup lock lint format typecheck test cov data quality splits augfig train-c0 train-c1 sweep mlflow-ui colab-bundle verify-checkpoint field-samples evaluate eval-figures field-check gradcam export export-static benchmark export-val evaluate-exported optimization-report serving-files api demo api-latency eda clean-notebooks check clean docker-build docker-demo docker-smoke docker-check docker-stress secrets setup-serve docker-build-stub readme-check

help:  ## List targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

setup:  ## Create the Python 3.11 venv and install pinned deps (DEC-001)
	uv venv --python 3.11 $(VENV)
	$(UVPIP) install --python $(VENV) -r requirements.txt -r requirements-dev.txt $(IDX)
	$(UVPIP) install --python $(VENV) -e . --no-deps

setup-serve:  ## Small install for the demo and the API only (no PyTorch)
	uv venv --allow-existing --python 3.11 $(VENV)
	$(UVPIP) install --python $(VENV) --require-hashes -r requirements-serve.txt
	$(UVPIP) install --python $(VENV) -e . --no-deps

lock:  ## Re-pin requirements*.txt from requirements*.in
	uv pip compile requirements.in -o requirements.txt --python-version 3.11 --emit-index-url $(IDX)
	uv pip compile requirements-serve.in -o requirements-serve.txt --python-version 3.11 --python-platform x86_64-manylinux_2_28 --generate-hashes $(IDX)
	uv pip compile requirements-dev.in -o requirements-dev.txt --python-version 3.11 --emit-index-url $(IDX)

lint:  ## ruff lint + format check
	$(VENV)/bin/ruff check .
	$(VENV)/bin/ruff format --check .

format:  ## Auto-format and fix imports
	$(VENV)/bin/ruff format .
	$(VENV)/bin/ruff check --fix .

typecheck:  ## mypy (strict) on src/
	$(VENV)/bin/mypy

test:  ## Fast tests (excludes @pytest.mark.slow)
	$(VENV)/bin/pytest -m "not slow"

cov:  ## Tests with coverage of src/leafscan
	$(VENV)/bin/pytest -m "not slow" --cov=src/leafscan --cov-report=term-missing

quality:  ## Phase 2 quality checks: corrupt files, duplicates, groups -> reports/data_quality.md
	$(PY) scripts/check_images.py

data:  ## Download PlantVillage from Kaggle into data/raw (D-01)
	$(PY) scripts/download_data.py

splits:  ## Phase 3 leakage-safe split -> data/processed/{train,val,test}.csv (test frozen)
	$(PY) scripts/make_splits.py

augfig:  ## Phase 4 augmentation figure -> reports/figures/augmentation_examples.png
	$(PY) scripts/augmentation_figure.py

train-c0:  ## C0 majority-class floor on validation -> reports/val_runs/C0.json
	MLFLOW_DISABLE_AGENT_HINT=1 $(PY) -m leafscan.train --condition C0 --summary-out reports/val_runs/C0.json

train-c1:  ## C1 frozen MobileNetV3-Small, CPU SUBSET 10 % -> reports/val_runs/C1-224.json
	MLFLOW_DISABLE_AGENT_HINT=1 $(PY) -m leafscan.train --condition C1 --fraction 0.1 --summary-out reports/val_runs/C1-224.json

sweep:  ## D-02 evidence: C1 at 160/192 px + latency table -> reports/resolution_sweep.md
	for s in 160 192; do MLFLOW_DISABLE_AGENT_HINT=1 $(PY) -m leafscan.train --condition C1 --fraction 0.1 --image-size $$s --summary-out reports/val_runs/C1-$$s.json; done
	$(PY) scripts/resolution_sweep.py

mlflow-ui:  ## Browse runs at http://127.0.0.1:5000
	$(VENV)/bin/mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db

evaluate:  ## Phase 7: ONE-TIME test evaluation of C0/C1/C3 -> reports/metrics.json (refuses a re-run)
	$(PY) scripts/evaluate_test.py

eval-figures:  ## Phase 7 figures from saved results (no new test pass) -> reports/figures/
	$(PY) scripts/eval_figures.py

field-check:  ## Phase 7: ONE-TIME lab-vs-field check of C3 -> reports/field_check.{json,md}
	$(PY) scripts/field_check.py

gradcam:  ## Phase 8 Grad-CAM overlays of C3 on seeded TEST samples -> reports/figures/gradcam/
	$(PY) scripts/gradcam_figures.py

export:  ## Phase 9: C3 -> fp32 ONNX, parity on 10 val images (QR-05-01), dynamic INT8 -> models/*.onnx
	$(PY) scripts/export_onnx.py

export-static:  ## Phase 9 (optional): static INT8 calibrated on seeded TRAIN images (after `make export`)
	$(PY) scripts/export_onnx.py --static

benchmark:  ## Phase 9: CPU latency PyTorch / ONNX fp32 / INT8, 1 and default threads (QR-10) -> reports/benchmark.json
	$(PY) scripts/benchmark.py

export-val:  ## Phase 9: pick the served model on VALIDATION (accuracy + benchmark targets) -> reports/export_val.json
	$(PY) scripts/validate_exported.py

evaluate-exported:  ## Phase 9: ONE-TIME test pass of the exported models (QR-05-02) -> reports/metrics_exported.json
	$(PY) scripts/evaluate_exported.py

optimization-report:  ## Phase 9: reports/optimization.md from the Phase 9 JSON reports
	$(PY) scripts/optimization_report.py

serving-files:  ## Phase 10: explain ONNX + CAM weights, parity vs Grad-CAM on val images -> configs/serving.json
	$(PY) scripts/build_serving.py

api:  ## Run the REST API at http://127.0.0.1:8000 (interactive docs at /docs)
	$(PY) -m app.api

demo:  ## Run the Gradio demo at http://127.0.0.1:7860
	$(PY) -m app.gradio_app

api-latency:  ## Phase 10: end-to-end API latency over localhost (target p95 <= 300 ms) -> reports/api_latency.json
	$(PY) scripts/api_latency.py

docker-build:  ## Phase 11: build the CPU image leafscan:local (local model files, checked by SHA-256)
	docker build -t leafscan:local .

docker-build-stub:  ## Same image with random weights: works without the model files (needs `make setup`)
	rm -rf dist/stub && mkdir -p dist/stub
	git archive HEAD | tar -x -C dist/stub
	$(PY) scripts/make_stub_models.py --out dist/stub
	docker build -t leafscan:stub dist/stub

docker-demo:  ## Run the demo container at http://127.0.0.1:7860 with Render's free limits
	docker run --rm --memory=512m --memory-swap=512m --cpus=0.1 -p 127.0.0.1:7860:10000 leafscan:local

docker-smoke:  ## Demo and API in the image: health, one prediction, refused upload, non-root
	scripts/smoke_container.sh leafscan:local

docker-check:  ## Phase 11: start-up, memory and latency under the free limits -> reports/container.json
	$(PY) scripts/container_check.py

docker-stress:  ## Phase 11: largest accepted photos under the free limits -> reports/container_stress.json
	$(PY) scripts/container_stress.py

readme-check:  ## QR-08: every number in README.md must match reports/
	$(PY) scripts/check_readme.py

secrets:  ## gitleaks on the full history, same version as CI (QR-09)
	docker run --rm --network none -v "$(CURDIR):/repo:ro" ghcr.io/gitleaks/gitleaks:v8.30.1 git --redact --exit-code 1 /repo

field-samples:  ## Download the D-04 field photos from PlantDoc (pinned commit) -> data/field_samples/
	$(PY) scripts/fetch_field_samples.py

colab-bundle:  ## Zip the committed repo (no data, models or secrets) for Colab -> dist/leafscan_colab.zip
	@git diff --quiet HEAD || (echo "commit first: the bundle is built from HEAD" && exit 1)
	mkdir -p dist
	git rev-parse HEAD > dist/BUNDLE_COMMIT
	git archive --format=zip --add-file=dist/BUNDLE_COMMIT -o dist/leafscan_colab.zip HEAD
	@ls -lh dist/leafscan_colab.zip

verify-checkpoint:  ## Verify every models/*.pt against its .sha256 (after copying from Drive)
	cd models && sha256sum -c *.sha256

eda:  ## Run the EDA notebook headless -> reports/figures/eda_*.png, reports/eda_summary.json
	$(VENV)/bin/jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --stdout > /dev/null

clean-notebooks:  ## Strip outputs from all notebooks before committing (QR-09)
	$(VENV)/bin/jupyter nbconvert --clear-output --inplace notebooks/*.ipynb

check: lint typecheck test  ## Everything CI runs (except gitleaks)

clean:  ## Remove caches (not data, models or mlruns)
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
