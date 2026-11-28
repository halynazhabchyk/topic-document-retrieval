# Образ із кодом програми: вебінтерфейс (Streamlit) і REST API (FastAPI) запускаються з нього
# різними командами (див. docker-compose.yml). Дані, індекси, калібрування та конфігурація не
# копіюються в образ — вони монтуються з диска лише для читання.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Спершу залежності (окремий шар кешується, доки не зміниться pyproject.toml).
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

# Процес працює не від root.
RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8501 8000

# За замовчуванням — вебінтерфейс; сервіс api у docker-compose.yml перевизначає команду.
CMD ["streamlit", "run", "src/topic_relevance/ui/app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
