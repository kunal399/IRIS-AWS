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

# Set the Lambda handler entry point
# This Lambda starts the SageMaker training pipeline
ENV PYTHONPATH=/app

# Entry point for Lambda
ENTRYPOINT ["python", "-m", "awslambdaric"]
CMD ["src.ds_code.training.training_pipeline.lambda_handler"]
