.PHONY: up health seed index test smoke eval load down clean baseline candidate rollback

up:
	docker compose up --build -d

health:
	curl -fsS http://localhost:8000/health
	curl -fsS http://localhost:8001/health

seed:
	docker compose exec app python tools/seed.py

index:
	docker compose exec app python tools/index_knowledge.py

test:
	python tools/validate_data.py
	python -m unittest discover -s tests -v

smoke:
	python tools/smoke_test.py

eval:
	docker compose restart app
	timeout /t 5 /nobreak > nul
	python tools/evaluate.py --config $(or $(CONFIG),baseline) --repeats 2 --include-custom
	
load:
	python tools/switch_config.py $(or $(CONFIG),baseline)
	docker compose restart app
	python tools/load_test.py --config $(or $(CONFIG),baseline) --requests 30 --all-levels

baseline:
	python tools/switch_config.py baseline
	docker compose restart app

candidate:
	python tools/switch_config.py candidate
	docker compose restart app

rollback:
	python tools/switch_config.py baseline
	docker compose restart app

down:
	docker compose down

clean:
	docker compose down -v
	rm -f data/app.db data/domain.db
