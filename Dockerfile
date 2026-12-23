FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install Python dependencies first for optimal layer caching
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY src/ ./src/
COPY tests/ ./tests/
COPY main.py ./

# Using ENTRYPOINT ["python"] + CMD ["main.py"] ensures both:
#   docker run -e API_KEY=... <image>
#   docker run -e API_KEY=... <image> main.py
# execute cleanly once and exit 0.
ENTRYPOINT ["python"]
CMD ["main.py"]
