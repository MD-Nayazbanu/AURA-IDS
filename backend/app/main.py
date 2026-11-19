
from fastapi import FastAPI

app = FastAPI(
    title="AURA-IDS",
    description="Adaptive, Unknown-aware and Resource-efficient Intrusion Detection System",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "project": "AURA-IDS",
        "message": "AURA-IDS backend is running!",
        "status": "active"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "AURA-IDS Backend"
    }
