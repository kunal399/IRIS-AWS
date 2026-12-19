FROM python:3.11-slim

WORKDIR /opt/program

COPY requirements-lab.txt /tmp/requirements-lab.txt
RUN pip install --no-cache-dir -r /tmp/requirements-lab.txt

COPY src/ds_code/inference/serve.py /opt/program/serve.py

ENV PYTHONUNBUFFERED=1
ENV SM_MODEL_DIR=/opt/ml/model
EXPOSE 8080

ENTRYPOINT ["python", "/opt/program/serve.py"]
