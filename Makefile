.DEFAULT_GOAL := help

PYTHON ?= .venv/bin/python
RUN_DIR := SIGReg/results/local/smoke-$(shell date -u +%Y%m%dT%H%M%SZ)

.PHONY: help test smoke figures report audit

help:
	@printf '%s\n' \
	  'Run from the repository root after installing SIGReg/requirements.txt.' \
	  'make test       Run the numerical and estimator tests.' \
	  'make smoke      Train two small models and plot them in a fresh local directory.' \
	  'make figures    Regenerate campaign figures and summaries from saved runs.' \
	  'make report     Regenerate figures and the main empirical report; no training.' \
	  'make audit      Recompute theorem constants into results/local/audit.json.' \
	  'Override the interpreter with PYTHON=python, or smoke output with RUN_DIR=path.'

test:
	"$(PYTHON)" -m unittest discover -s SIGReg -p 'test_*.py' -v

smoke:
	"$(PYTHON)" SIGReg/sigreg_full_matrix.py --d 32 --batch-sizes 32 --seeds 0 \
	  --steps 200 --slices 32 --lr .003 --min-lr-ratio .01 \
	  --log-every 100 --log-directions 256 --eval-directions 2048 --output "$(RUN_DIR)"
	"$(PYTHON)" SIGReg/plot_results.py --training "$(RUN_DIR)"
	@printf 'Smoke run and figures: %s\n' "$(RUN_DIR)"

figures:
	"$(PYTHON)" SIGReg/analyze_campaign.py
	"$(PYTHON)" SIGReg/analyze_campaign.py --directory SIGReg/results/empirical_followups --no-plots

report: figures
	"$(PYTHON)" SIGReg/report_campaign.py

audit:
	"$(PYTHON)" SIGReg/audit.py --output SIGReg/results/local/audit.json
