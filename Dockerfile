FROM python:3.12-slim

WORKDIR /app

# CPU-only PyTorch keeps the image much smaller than the default build
RUN pip install --no-cache-dir --retries 10 --default-timeout 120 torch --index-url https://download.pytorch.org/whl/cpu

# Install dependencies first so Docker can cache this layer
COPY requirements.txt .
RUN pip install --no-cache-dir --retries 10 --default-timeout 120 -r requirements.txt

# Application code and the policy PDF
COPY main.py rag_graph.py api.py ./
COPY documents ./documents

EXPOSE 8000

# OPENAI_API_KEY is passed at runtime (never baked into the image)
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
