FROM python:3.12-slim
WORKDIR /app

# Node + the Context7 MCP server (runs as a stdio subprocess of the agent).
RUN apt-get update \
 && apt-get install -y --no-install-recommends nodejs npm \
 && npm install -g @upstash/context7-mcp \
 && apt-get clean && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
