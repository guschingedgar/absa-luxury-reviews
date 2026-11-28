# Streamlit demo, running on CPU.
#
# Build:
#   docker build -t absa-demo .
# Run (the trained model folder is mounted, not copied into the image):
#   docker run -p 8501:8501 -v /path/to/final_pipeline_roberta_both/seed_42:/app/model absa-demo
# Then open http://localhost:8501
FROM python:3.11-slim

WORKDIR /app

# CPU-only PyTorch first (much smaller than the GPU build), then the other packages
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY . .

# Where the app looks for the model and the premium fashion summary
ENV MODEL_DIR=/app/model \
    LUXURY_SUMMARY=/app/model/luxury_aspect_summary.csv

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
