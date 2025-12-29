# 1. Base Image: Use Python 3.9 slim version (lightweight and clean)
FROM python:3.9-slim

# 2. Set Working Directory: Create and set '/app' as the working directory inside the container
WORKDIR /app

# 3. Install System Dependencies:
# 'libgomp1' is a system library required by LightGBM. This step is critical.
RUN apt-get update && apt-get install -y libgomp1 && rm -rf /var/lib/apt/lists/*

# 4. Copy Requirements: Copy only the requirements file first to leverage Docker cache
COPY requirements.txt .

# 5. Install Python Packages: Install dependencies listed in requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# 6. Copy Project Files: Copy the entire project code into the container
COPY . .

# 7. Set Runtime Directory: Switch to the 'src' directory where app.py resides
WORKDIR /app/src

# 8. Command: The command to run when the container starts
# --host 0.0.0.0 allows the server to be accessible from outside the container
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]