# The app image: the dashboard (Streamlit) and the model service (FastAPI) over the results
# bundle. No database and no modelling libraries: only app/requirements*.txt.
# Built and run by `docker compose up` (services `dashboard` and `api` in compose.yaml).
FROM python:3.12-slim

# Don't write .pyc files; print logs straight away
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src

WORKDIR /app

# Dependencies first, so code changes don't reinstall them (Docker layer cache)
COPY app/requirements.txt app/requirements-api.txt app/
RUN pip install --no-cache-dir -r app/requirements.txt -r app/requirements-api.txt

COPY .streamlit/ .streamlit/
COPY src/caz/ src/caz/
COPY app/streamlit_app.py app/
COPY data/bundle/ data/bundle/

# Run as an unprivileged user, not root
RUN useradd --create-home appuser
USER appuser

EXPOSE 8501 8000
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.headless=true"]
