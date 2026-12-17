FROM python:3.11-slim
WORKDIR /opt/justick
COPY rebuild/requirements.txt rebuild/requirements.txt
COPY app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir -r app/requirements.txt
COPY rebuild/justick.py rebuild/crops.py rebuild/
COPY app/backend app/backend
COPY app/ingest app/ingest
COPY data/Data_250610/*.csv data/Data_250610/
ENV JUSTICK_STATE=/state OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
CMD ["uvicorn","app.backend.api:app_factory","--factory","--host","0.0.0.0","--port","8000"]
