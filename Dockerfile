# Dockerfile

# Use an official Python runtime as a parent image
FROM python:3.11-slim as base

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE 1
ENV PYTHONUNBUFFERED 1

# Set the working directory in the container
WORKDIR /app

# Install system dependencies if needed (unlikely for this project, but example shown)
# RUN apt-get update && apt-get install -y --no-install-recommends some-package && rm -rf /var/lib/apt/lists/*

# Create a non-root user
RUN addgroup --system app && adduser --system --group app

# --- Builder Stage ---
FROM base as builder

# Install build dependencies (if any specific ones were needed)
# RUN pip install --no-cache-dir some-build-tool

# Install Python dependencies
COPY requirements.txt .
# Ensure pip is up-to-date and install requirements
RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# Download NLTK data required by vector_store.py
# Define the target directory
ENV NLTK_DATA=/usr/local/share/nltk_data
# Ensure the directory exists and is writable by root before downloading
USER root
RUN mkdir -p $NLTK_DATA && chown app:app $NLTK_DATA
# Download data to the specified directory
RUN python -m nltk.downloader -d $NLTK_DATA punkt stopwords wordnet
# Switch back to app user
USER app 

# --- Final Stage --- 
FROM base as final

# Copy installed packages from builder stage
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy NLTK data from builder stage
# Ensure target dir exists in final stage too (though it should)
ENV NLTK_DATA=/usr/local/share/nltk_data
RUN mkdir -p $NLTK_DATA && chown app:app $NLTK_DATA # Run as root briefly
USER app # Switch back before copying
COPY --from=builder --chown=app:app $NLTK_DATA $NLTK_DATA

# Copy application code
# Ensure src has an __init__.py if running with -m
COPY ./src ./src
COPY reset_db.py .

# Set NLTK_DATA environment variable (redundant but harmless)
ENV NLTK_DATA=/usr/local/share/nltk_data

# Verify Python version before startup
USER root
RUN echo "Python version check:" && python --version && echo "F-string support should be available in Python 3.6+"
# Verify f-string compatibility by running a simple test
RUN python -c "name='Docker'; print(f'Hello {name}, f-strings are working!')"
USER app

# Switch to the non-root user
USER app

# Command to run the application using the module execution path
CMD ["python", "-m", "src.hello_jina"] 