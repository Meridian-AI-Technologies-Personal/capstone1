.PHONY: build-kb check-jira check-azure check-keyvault cli run test lint eval eval-answers eval-faithfulness scenarios usage fetch-data curate-kb validate-kb export-qa validate-golden

fetch-data:
	python scripts/fetch_datasets.py

curate-kb:
	python scripts/curate_hr_dataset.py

validate-kb:
	python scripts/validate_kb.py

export-qa:
	python scripts/export_qa_pairs.py

validate-golden:
	python scripts/validate_golden.py

build-kb:
	python -m scripts.build_kb

check-jira:
	python scripts/check_jira.py

cli:
	python -m app.ui.cli

run:
	python -m chainlit run app/ui/chainlit_app.py

lint:
	ruff check . && ruff format --check .

test:
	pytest tests/unit tests/integration tests/e2e --cov=app --cov-fail-under=80

eval:
	python -m scripts.run_eval

eval-answers:
	python -m scripts.eval_answers

eval-faithfulness:
	python -m scripts.eval_faithfulness

scenarios:
	python scripts/run_scenarios.py

check-azure:
	python scripts/check_azure.py

check-keyvault:
	python scripts/check_keyvault.py

usage:
	python scripts/usage_report.py
