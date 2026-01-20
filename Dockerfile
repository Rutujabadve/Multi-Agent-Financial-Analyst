# 1. Use an official Python base image
FROM python:3.11-slim

# 2. Set environment variables
ENV PYTHONDONTWRITEBYTECODE 1
ENV PYTHONUNBUFFERED 1
ENV PYTHONPATH=/app

# 3. Set work directory
WORKDIR /app

# 4. Install system dependencies (needed for some python packages)
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 5. Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 6. Pre-download the embedding model 
# This ensures the container starts instantly without downloading 400MB+ on first run
RUN python -c "from langchain_huggingface import HuggingFaceEmbeddings; HuggingFaceEmbeddings(model_name='all-mpnet-base-v2')"

# 7. Copy the project files
COPY src/ /app/src/
COPY data/ /app/data/
# 8. Expose the port the app runs on
EXPOSE 8001

# 9. Command to run the application
CMD ["uvicorn", "src.api.server:server", "--host", "0.0.0.0", "--port", "8001"]
