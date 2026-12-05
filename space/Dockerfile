# Hugging Face Space: the Streamlit demo, running on a free CPU.
# The trained model is not in this repository: it is downloaded from the
# Hugging Face model repository named in MODEL_REPO when the Space is built.
FROM python:3.11-slim

# Hugging Face runs Spaces as a user with id 1000
RUN useradd -m -u 1000 user
WORKDIR /app

# CPU-only PyTorch first (much smaller than the GPU build), then the other packages
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
USER user
ENV HOME=/home/user \
    MODEL_DIR=/app/model \
    LUXURY_SUMMARY=/app/model/luxury_aspect_summary.csv

# Download the trained model (set as a variable in the Space settings)
ARG MODEL_REPO
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('${MODEL_REPO}', local_dir='/app/model')"

# The base encoder (roberta-base) is fetched once here, so the first visitor does not wait for it
RUN python -c "from transformers import AutoModel; AutoModel.from_pretrained('roberta-base')"

EXPOSE 7860
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.enableXsrfProtection=false", "--server.enableCORS=false"]
