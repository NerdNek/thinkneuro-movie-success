# One-command pipeline. Uses the project venv when it exists.
PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)

.PHONY: all test download app

all:
	$(PYTHON) -m src.run_all

test:
	$(PYTHON) -m pytest -q

download:
	$(PYTHON) -m src.download

app:
	$(PYTHON) -m streamlit run app/streamlit_app.py
