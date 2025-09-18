#!/usr/bin/env python3
"""
Startup script for the AI Face Rating Backend API
"""
import uvicorn
import os
from src.core.config import settings

if __name__ == "__main__":
    # Ensure required directories exist
    os.makedirs("data/logs", exist_ok=True)
    os.makedirs("data/uploads/images", exist_ok=True)
    os.makedirs("data/uploads/audio", exist_ok=True)
    
    print(f"Starting {settings.APP_NAME}...")
    print(f"API will be available at: http://localhost:8000")
    print(f"API Documentation: http://localhost:8000/docs")
    print(f"Health Check: http://localhost:8000/health")
    
    uvicorn.run(
        "src.core.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level=settings.LOG_LEVEL.lower()
    )