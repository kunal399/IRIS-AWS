FROM nexus-docker.enterprise-tools.aws.delta.com/python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/
COPY __init__.py .

# Set environment
ENV PYTHONPATH=/app

# Entry point for inference serving
ENTRYPOINT ["python"]
CMD ["-m", "src.ds_code.inference.inference"]
