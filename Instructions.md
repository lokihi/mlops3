Чтобы запустить:
docker compose up --build -d
python -m pip install -r requirements.txt

Для использования api openai в .env нужно добавить токен

Запуск тестов без API ключа:
make test
make seed
