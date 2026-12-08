PYTHON ?= python3
VENV := .venv
PY := $(VENV)/bin/python

.PHONY: venv demo results synth test clean

venv: $(VENV)/.installed

$(VENV)/.installed: requirements.lock
	$(PYTHON) -m venv --clear $(VENV)
	$(PY) -m pip install -q -r requirements.lock
	touch $@

demo: venv
	@$(PY) -m twinprior demo

results: venv
	@$(PY) -m twinprior results

synth: venv
	@$(PY) -m twinprior synth

test: venv
	@$(PY) -m unittest discover -s tests -t .

clean:
	rm -rf out .venv data/raw
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
