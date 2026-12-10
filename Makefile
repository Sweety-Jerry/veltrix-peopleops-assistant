.PHONY: install run test lint docker-up docker-down

PYTHON ?= python

install:
	$(PYTHON) -m pip install -r requirements-dev.txt

run:
	uvicorn app.main:app --host 0.0.0.0 --port 8000

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check app tests

docker-up:
	docker compose up --build

docker-down:
	docker compose down
