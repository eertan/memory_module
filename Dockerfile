# Dockerfile
# This file builds the Docker image for the FastAPI application.

# Use a Python 3.11 base image
FROM python:3.13-slim

# Set the working directory in the container
WORKDIR /app

RUN apt-get update && apt-get install -y libpq-dev gcc

# Copy the requirements file and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . .

# Expose the port the app runs on
EXPOSE 8000

# Command to run the application with uvicorn
CMD ["uvicorn", "memory:app", "--host", "0.0.0.0", "--port", "8000"]

