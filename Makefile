.DEFAULT_GOAL := help

PYTHON ?= .venv/bin/python
RUN_DIR := SIGReg/results/local/smoke-$(shell date -u +%Y%m%dT%H%M%SZ)

.PHONY: help test check-docs smoke figures report audit

help:
	@printf '%s\n' \
	  'Run from the repository root after installing SIGReg/requirements.txt.' \
	  'make test       Run the numerical and estimator tests.' \
	  'make check-docs Check Markdown math syntax and GitHub-blocked macros.' \
	  'make smoke      Train two small models and plot them in a fresh local directory.' \
	  'make figures    Regenerate original linear figures and summaries; no training.' \
	  'make report     Regenerate original linear figures and report; no training.' \
	  'make audit      Recompute theorem constants into results/local/audit.json.' \
	  'Override the interpreter with PYTHON=python, or smoke output with RUN_DIR=path.'

test:
	"$(PYTHON)" -m unittest discover -s SIGReg -p 'test_*.py' -v

check-docs:
	"$(PYTHON)" scripts/check_markdown_math.py

smoke:
	"$(PYTHON)" SIGReg/sigreg_full_matrix.py --d 32 --batch-sizes 32 --seeds 0 \
	  --steps 200 --slices 32 --lr .003 --min-lr-ratio .01 \
	  --log-every 100 --log-directions 256 --eval-directions 2048 --output "$(RUN_DIR)"
	"$(PYTHON)" SIGReg/plot_results.py --training "$(RUN_DIR)"
	@printf 'Smoke run and figures: %s\n' "$(RUN_DIR)"

figures:
	"$(PYTHON)" SIGReg/analyze_campaign.py
	"$(PYTHON)" SIGReg/analyze_campaign.py --directory SIGReg/results/empirical_followups --no-plots
	"$(PYTHON)" SIGReg/plot_results.py --training SIGReg/results/empirical_d128_n32
	"$(PYTHON)" SIGReg/plot_results.py --training SIGReg/results/expected_d128
	"$(PYTHON)" SIGReg/plot_results.py --sweep SIGReg/results/sweep.csv

report: check-docs figures
	"$(PYTHON)" SIGReg/report_campaign.py
	"$(PYTHON)" scripts/check_markdown_math.py

audit:
	"$(PYTHON)" SIGReg/audit.py --output SIGReg/results/local/audit.json
