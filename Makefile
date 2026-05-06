PYTHON=python3

.PHONY: install train api dashboard test docker-build docker-up

install:
	$(PYTHON) -m pip install -r requirements.txt

train:
	$(PYTHON) -m src.pipeline

api:
	uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

dashboard:
	streamlit run dashboard/app.py

test:
	pytest -q

docker-build:
	docker build -t customer-segmentation .

docker-up:
	docker-compose up --build
