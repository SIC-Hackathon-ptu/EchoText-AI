"""FastAPI REST and WebSocket route modules for EchoText AI."""

from backend.api.routes_events import router as events_router
from backend.api.routes_health import router as health_router
from backend.api.routes_profile import router as profile_router
from backend.api.ws_listen import PACKET_HEADER, decode_audio_packet, router as ws_router

__all__ = [
    "PACKET_HEADER",
    "decode_audio_packet",
    "events_router",
    "health_router",
    "profile_router",
    "ws_router",
]
