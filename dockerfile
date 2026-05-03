# Use an official lightweight Python image
FROM python:3.11-slim

# Prevent Python from writing pyc files and buffering stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set the working directory
WORKDIR /app

#  added pkg-config/cmake 
# which are often needed for heavy lifting libraries like ChromaDB.
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    cmake \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Copy the requirements file
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy app.py, agents.py, and any other files
COPY . .

# Expose Streamlit's default port
EXPOSE 8501

# Add a healthcheck to monitor the app status
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health

# Run the app[cite: 1]
ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]