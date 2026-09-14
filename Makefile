# =============================================================================
# Makefile — BTC-FX Research Project
# Usage:
#   make help        → show all commands
#   make setup       → create environment
#   make all         → run full pipeline
#   make data        → collect and clean data
#   make features    → build features
#   make models      → train all models
#   make evaluate    → run evaluation suite
#   make dashboard   → launch Streamlit app
#   make test        → run unit tests
#   make clean       → remove generated files
# =============================================================================

.PHONY: help setup all data features models evaluate dashboard test clean lint pre-commit

PYTHON = python
CONDA_ENV = btc_fx_research

help:
	@echo ""
	@echo "BTC-FX Research Project — Available Commands"
	@echo "============================================="
	@echo "  make setup      Create conda environment"
	@echo "  make all        Run full pipeline end-to-end"
	@echo "  make data       Collect and clean all data"
	@echo "  make features   Build feature set"
	@echo "  make models     Train all models"
	@echo "  make evaluate   Run full evaluation suite"
	@echo "  make dashboard  Launch Streamlit dashboard"
	@echo "  make test       Run unit tests"
	@echo "  make lint       Run code linting"
	@echo "  make clean      Remove generated outputs
  make pre-commit Install pre-commit hooks"
	@echo ""

# -----------------------------------------------------------------------------
# Setup
# -----------------------------------------------------------------------------
setup:
	conda env create -f environment.yml
	@echo "Environment created. Run: conda activate $(CONDA_ENV)"

pre-commit:
	pip install pre-commit
	pre-commit install
	@echo "Pre-commit hooks installed."

# -----------------------------------------------------------------------------
# Full pipeline
# -----------------------------------------------------------------------------
all: data features models evaluate
	@echo "Full pipeline complete."

# -----------------------------------------------------------------------------
# Data pipeline
# -----------------------------------------------------------------------------
data:
	@echo "Step 2: Collecting data..."
	$(PYTHON) -m src.data.collect
	@echo "Cleaning data..."
	$(PYTHON) -m src.data.clean
	@echo "Data pipeline complete."

# -----------------------------------------------------------------------------
# Feature engineering
# -----------------------------------------------------------------------------
features:
	@echo "Step 4: Building features..."
	$(PYTHON) -m src.features.build
	@echo "Features complete."

# -----------------------------------------------------------------------------
# Model training
# -----------------------------------------------------------------------------
models: models-econometric models-ml models-dl

models-econometric:
	@echo "Step 5: Training econometric models..."
	$(PYTHON) -m src.models.econometric

models-ml:
	@echo "Step 6: Training ML models..."
	$(PYTHON) -m src.models.ml

models-dl:
	@echo "Step 7: Training deep learning models..."
	$(PYTHON) -m src.models.dl

# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------
evaluate:
	@echo "Step 8: Running evaluation suite..."
	$(PYTHON) -m src.evaluation.metrics
	@echo "Evaluation complete. Results in results/tables/"

# -----------------------------------------------------------------------------
# Dashboard
# -----------------------------------------------------------------------------
dashboard:
	@echo "Launching Streamlit dashboard..."
	streamlit run app/dashboard.py

# -----------------------------------------------------------------------------
# Testing
# -----------------------------------------------------------------------------
test:
	@echo "Running unit tests..."
	pytest tests/ -v --tb=short
	@echo "Tests complete."

# -----------------------------------------------------------------------------
# Linting
# -----------------------------------------------------------------------------
lint:
	ruff check src/ tests/
	@echo "Lint complete."

# -----------------------------------------------------------------------------
# Clean
# -----------------------------------------------------------------------------
clean:
	@echo "Cleaning generated outputs..."
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	@echo "Clean complete. Raw data and models preserved."

clean-results:
	@echo "Removing results (figures, tables)..."
	rm -rf results/figures/*
	rm -rf results/tables/*
	@echo "Results cleaned. Models preserved."

clean-all: clean clean-results
	@echo "Removing processed data and models..."
	rm -rf data/interim/*
	rm -rf data/processed/*
	rm -rf results/models/*
	@echo "Full clean complete."
