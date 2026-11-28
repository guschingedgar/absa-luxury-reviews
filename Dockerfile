# Runs the Streamlit demo. Build:  docker build -t absa-demo .
# Run:  docker run -p 8501:8501 -v $(pwd)/outputs:/app/outputs absa-demo
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
