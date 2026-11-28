.PHONY: install data train test lint serve simulate drift-demo drift mlflow docker-build docker-run clean

export PYTHONPATH := src

install:
	pip install -r requirements-dev.txt

data:
	python scripts/generate_data.py

train:
	python -m fraud.train

test:
	pytest -q

lint:
	ruff check .

serve:
	uvicorn fraud.api:app --reload --port 8000

simulate:
	python scripts/simulate_traffic.py --n 5000

drift-demo:
	rm -f logs/predictions.jsonl
	python scripts/simulate_traffic.py --n 5000 --local --drift
	python -m fraud.monitoring || true

drift:
	python -m fraud.monitoring

mlflow:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

docker-build:
	docker build -t fraud-api .

docker-run:
	docker run --rm -p 8000:8000 -v $(PWD)/logs:/app/logs fraud-api

clean:
	rm -rf artifacts logs reports mlruns mlflow.db data/raw/synthetic_transactions.csv data/processed
