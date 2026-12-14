from fastapi import FastAPI

from ..observability.logging import setup as setup_logging
from .errors import register_handlers
from .limits import install_limits
from .metrics import METRICS_PATH, metrics_response, record_request
from .routes import router


def create_app() -> FastAPI:
    setup_logging()
    app = FastAPI(title="nba-predictor", version="0.1.0")
    app.include_router(router, prefix="/v1")
    app.add_api_route(METRICS_PATH, metrics_response, include_in_schema=False)
    app.middleware("http")(record_request)
    install_limits(app)
    register_handlers(app)
    return app


app = create_app()
