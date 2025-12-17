import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.api.v1.routes_ai import router as ai_router
from src.web.routes.route_canvas import router as view_router
from src.core.logger import setup_logger
from fastapi.staticfiles import StaticFiles

logger = setup_logger()

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost",
        "http://localhost:80",
        "http://localhost:8080",  # Frontend port
        "http://localhost:4200",
        "http://localhost:3000",
        "http://frontend",
        "http://backend",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "web/static")), name="static")

app.include_router(ai_router, prefix="/api/v1")
app.include_router(view_router, prefix="")

@app.get("/health")
async def ping():
    logger.info("Health check endpoint called")
    return {"msg": "ok"}