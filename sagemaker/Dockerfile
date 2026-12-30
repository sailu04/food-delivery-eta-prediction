FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY inference.py .
COPY serve /usr/local/bin/serve

RUN chmod +x /usr/local/bin/serve

ENTRYPOINT ["serve"]