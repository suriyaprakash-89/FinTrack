# Use an official Python runtime as a parent image
FROM python:3.11-slim

# Set the working directory in the container
WORKDIR /app

# Install system dependencies required for OCR (Tesseract and Poppler)
# This is the magic step that installs the software your app needs
RUN apt-get update && apt-get install -y \
    tesseract-ocr \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

# Copy the requirements file into the container
COPY requirements.txt .

# Install any needed packages specified in requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of your application's code into the container
COPY . .

# Tell Docker that the container listens on port 10000 (Render's default)
EXPOSE 10000

# Define the command to run your app using Gunicorn
CMD ["gunicorn", "--bind", "0.0.0.0:10000", "app:app"]