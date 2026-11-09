PYTHON := python3
VENV_NAME := .venv
VENV_BIN := $(VENV_NAME)/bin
VENV_PYTHON := $(VENV_BIN)/python3
VENV_PIP := $(VENV_BIN)/pip
SRC := src
PROJECT := $(SRC)/recommender
export PYTHONPATH := src
RM := rm -rf

.PHONY: help venv install run test lint format clean fclean re

help:
	@echo "Available commands:"
	@echo "  make venv    : Create virtual environment"
	@echo "  make install : Install dependencies from requirements.txt"
	@echo "  make run     : Run the main application"
	@echo "  make test    : Run unit tests"
	@echo "  make lint    : Lint code using Ruff"
	@echo "  make format  : Format code using Ruff"
	@echo "  make clean   : Remove cached files only"
	@echo "  make fclean  : Remove virtual environment and cached files"

# 1. Create the venv if it doesn't exist
$(VENV_BIN)/activate:
	$(PYTHON) -m venv $(VENV_NAME)
	$(VENV_PIP) install --upgrade pip

# Alias for creating the environment
venv: $(VENV_BIN)/activate

# 2. Install dependencies (automatically builds venv if missing)
.venv/.installed: $(VENV_BIN)/activate requirements.txt requirements-dev.txt
	$(VENV_PIP) install -r requirements.txt -r requirements-dev.txt
	touch .venv/.installed

# Alias for installing
install: .venv/.installed

# 3. Run the application
run: install
	$(VENV_PYTHON) $(PROJECT)/main.py

# 4. Test
test: install
	$(VENV_PYTHON) -m pytest

# 5. Lint
lint: install
	$(VENV_PYTHON) -m ruff check $(SRC)

# 6. Format
format: install
	$(VENV_PYTHON) -m ruff format $(SRC)

# 7. Clean caches
clean:
	$(RM) .pytest_cache .ruff_cache
	find . -type d -name "__pycache__" -exec $(RM) {} +
	find . -type f -name "*.pyc" -delete

# 8. Full clean
fclean: clean
	$(RM) $(VENV_NAME)

# 9. Rebuild and run
re: fclean run