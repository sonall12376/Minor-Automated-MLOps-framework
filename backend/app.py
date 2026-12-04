
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import settings
from backend.database import check_database, engine
from backend.models import Base

# Import API routers
from backend.routes.production import router as production_router
from backend.routes.drift import router as drift_router
from backend.routes.history import router as history_router
from backend.routes.simulation import router as simulation_router
from backend.routes.copilot import router as copilot_router
from backend.routes.incidents import router as incidents_router


# Initialize FastAPI application
app = FastAPI(
    title=settings.app_name,
    version="0.1.0"
)


# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=(
        ["*"]
        if settings.cors_origins == "*"
        else settings.cors_origins.split(",")
    ),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Database initialization
@app.on_event("startup")
def startup():
    if engine is not None:
        Base.metadata.create_all(bind=engine)


# Root endpoint
@app.get("/")
def root():
    return {
        "message": "Automated MLOps Monitoring API is running"
    }


# Health endpoint
@app.get("/health")
def health():
    db_ok = check_database()

    return {
        "status": "healthy" if db_ok else "degraded",
        "database": (
            "connected"
            if db_ok
            else "not_configured_or_unavailable"
        )
    }


# Register existing API routers
app.include_router(
    production_router,
    prefix=settings.api_prefix
)

app.include_router(
    drift_router,
    prefix=settings.api_prefix
)

app.include_router(
    history_router,
    prefix=settings.api_prefix
)

app.include_router(
    simulation_router,
    prefix=settings.api_prefix
)


# Register AI Copilot router
app.include_router(
    copilot_router,
    prefix=settings.api_prefix
)
# Register Incident Manager router
app.include_router(
    incidents_router,
    prefix=settings.api_prefix
)