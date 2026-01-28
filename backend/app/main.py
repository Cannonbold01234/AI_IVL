"""FastAPI main application."""
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import logging
import time

from app.api.routes import router
from app.config import settings

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper()),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Biometric Identity System",
    description="Production-grade biometric identity system for laptop-based payments",
    version="1.0.0"
)

# Request logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all incoming HTTP requests."""
    start_time = time.time()
    
    # Log request
    logger.info("=" * 80)
    logger.info(f"INCOMING REQUEST: {request.method} {request.url.path}")
    logger.info(f"  Client: {request.client.host if request.client else 'unknown'}")
    logger.info(f"  Headers: {dict(request.headers)}")
    
    try:
        response = await call_next(request)
        process_time = time.time() - start_time
        
        # Log response
        logger.info(f"RESPONSE: {response.status_code} ({process_time:.3f}s)")
        logger.info("=" * 80)
        
        return response
    except Exception as e:
        process_time = time.time() - start_time
        logger.error(f"REQUEST ERROR after {process_time:.3f}s: {type(e).__name__}: {str(e)}", exc_info=True)
        logger.error("=" * 80)
        raise

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8000",  # Frontend on port 8000
        "http://localhost:3000",   # Fallback for direct access
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Exception handler for validation errors
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle Pydantic validation errors with better error messages."""
    errors = exc.errors()
    error_messages = []
    for error in errors:
        field = " -> ".join(str(loc) for loc in error["loc"])
        message = error["msg"]
        error_messages.append(f"{field}: {message}")
    
    error_detail = "; ".join(error_messages)
    logger.warning(f"Validation error for {request.url.path}: {error_detail}")
    
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": f"Validation error: {error_detail}"}
    )

# Include routes
app.include_router(router, prefix="/api", tags=["identity"])


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Biometric Identity System API",
        "version": "1.0.0"
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
        log_level=settings.log_level.lower(),
        access_log=True  # Enable access logs
    )
