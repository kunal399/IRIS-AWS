FROM python:3.11-slim

WORKDIR /opt/ml/code

COPY requirements-lab.txt /tmp/requirements-lab.txt
RUN pip install --no-cache-dir -r /tmp/requirements-lab.txt

COPY src/ds_code/training/iris_train.py /opt/ml/code/train.py

ENV PYTHONUNBUFFERED=1
ENV SM_MODEL_DIR=/opt/ml/model

ENTRYPOINT ["python", "/opt/ml/code/train.py"]
