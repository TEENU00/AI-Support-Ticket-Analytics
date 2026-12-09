FROM python:3.11-slim

WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY ui ./ui
COPY data ./data
COPY .streamlit ./.streamlit

ENV PYTHONUNBUFFERED=1

EXPOSE 8000 8501
