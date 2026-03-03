FROM nvcr.io/nvidia/pytorch:24.05-py3

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

# Copy source first — needed for pip install
COPY pyproject.toml .
COPY app/ app/
COPY pipeline/ pipeline/

# Install production dependencies only (no dev extras)
RUN pip install --no-cache-dir .

# Non-root user for security
RUN groupadd -r roadsense && useradd -r -g roadsense -m roadsense \
    && chown -R roadsense:roadsense /app

USER roadsense

# Download YOLO model as the roadsense user so cache is accessible
RUN python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"

EXPOSE 8787

ENV COSMOS_API_URL=http://host.docker.internal:8004/v1
ENV COSMOS_MODEL=nvidia/cosmos-reason2-8b

ENTRYPOINT ["roadsense"]
