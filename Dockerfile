# Use an official Python runtime as a parent image
FROM python:3.12-slim

# Set the working directory in the container
WORKDIR /app

# Install system dependencies (needed for some ML libraries)
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    software-properties-common \
    && rm -rf /var/lib/apt/lists/*

# Copy your requirements first for better caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of your project files
COPY . .

# Expose the port FastAPI runs on
EXPOSE 7860

# Command to run the application
# Hugging Face Spaces uses port 7860 by default
CMD ["uvicorn", "backend.api:app", "--host", "0.0.0.0", "--port", "7860"]