FROM python:3.12-slim

WORKDIR /app

# Install git + build tools for scikit-fem / gdstk wheels if needed
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

# Install MicroRing Studio directly from the public GitHub repository
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir "git+https://github.com/ZhihaoRenKevin/microring-studio.git@v4.0.0"

# Hugging Face Spaces listens on port 7860 with non-root user 1000
RUN useradd -m -u 1000 user && mkdir -p /app/outputs && chown -R user:user /app
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    MICRORING_OUTPUT_DIR=/app/outputs

EXPOSE 7860

CMD ["uvicorn", "microring.app_server:create_app", "--factory", "--host", "0.0.0.0", "--port", "7860"]
