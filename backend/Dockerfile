FROM python:3.11-slim

# Install system deps for audio processing
RUN apt-get update && apt-get install -y \
    libsndfile1 \
    ffmpeg \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-warm the numba JIT cache at build time (not first request) so a freshly started
# or autoscaled container doesn't eat the ~2s compile cost on its first real job.
RUN python -c "\
import numpy as np; \
from mastering_engine import MasteringEngine; \
sr = 22050; \
y = (0.1*np.random.randn(2, sr)).astype(np.float64); \
MasteringEngine().master(y, sr); \
print('numba JIT cache warmed')"

EXPOSE 8000

# --workers 1: the job store is an in-memory dict in this process. Running more than
# one uvicorn worker would split job state across processes and break status polling —
# scale horizontally with multiple containers behind a load balancer + shared Redis
# job store instead of multiple workers in one container. See README "Scaling" notes.
#
# Shell form (not exec-form array) so $PORT actually expands: Render injects PORT at
# runtime (default 10000) and expects the app to bind to it, not to a hardcoded port.
# Falls back to 8000 for local `docker run`/docker-compose where PORT isn't set.
CMD sh -c "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"
