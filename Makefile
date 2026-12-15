# Real-time multimodal voice agent. `make help` lists targets.
UV ?= uv
CHROME ?= google-chrome
.DEFAULT_GOAL := help

help:  ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*## "}{printf "  %-16s %s\n", $$1, $$2}'

setup: ## install dependencies + download on-device models (~420 MB)
	$(UV) sync
	$(UV) run python scripts/download_models.py

models: ## download/verify on-device models only
	$(UV) run python scripts/download_models.py

run: ## start the agent (reads .env) -> http://localhost:8080
	$(UV) run voiceagent

run-mock: ## start the agent with the offline mock VLM (no GPU / key needed)
	VA_LLM_BACKEND=mock $(UV) run voiceagent

test: ## unit + integration + backend tests (~1 min, CPU only)
	$(UV) run pytest -q

lint: ## static checks (ruff)
	$(UV) run ruff check .

browser-test: ## headless-Chrome check of the web client (CHROME="flatpak run com.google.Chrome" on Flatpak)
	$(UV) run python scripts/browser_e2e.py --chrome "$(CHROME)" $(ARGS)

bench-vad: ## Phase 1: VAD precision / endpointing (offline)
	$(UV) run python bench/bench_vad.py

bench-vision: ## Phase 2: frame filtering, compute vs retention (offline)
	$(UV) run python bench/bench_vision.py

bench-ttfab: ## Phase 3: TTFAB over repeated runs + visual-verbal accuracy (uses .env VLM)
	$(UV) run python bench/bench_ttfab.py --repeat 3 --label $${LABEL:-default}

bench-bargein: ## Phase 4: barge-in cancellation latency (uses .env VLM)
	$(UV) run python bench/bench_bargein.py --runs 20 --label $${LABEL:-default}

bench: bench-vad bench-vision bench-ttfab bench-bargein report ## all benchmarks + report tables

report: ## regenerate docs/RESULTS.md from results/*.json
	$(UV) run python bench/report.py

demo-video: ## render the scripted demo against the VLM in .env -> docs/demo-simulation.mp4
	$(UV) run python bench/render_demo.py

demo-mock: ## render the same demo fully offline (mock VLM) -> docs/demo-simulation-mock.mp4
	VA_LLM_BACKEND=mock $(UV) run python bench/render_demo.py --out docs/demo-simulation-mock.mp4

docker-build: ## build the CPU agent image
	docker build -t voiceagent .

docker-up: ## run the agent in Docker (VLM settings from .env)
	docker compose up --build

.PHONY: help setup models run run-mock test lint browser-test bench-vad bench-vision bench-ttfab bench-bargein bench report demo-video demo-mock docker-build docker-up
