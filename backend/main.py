import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from .stt import Transcriber
from .ws import router

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.transcriber = Transcriber(os.getenv("WHISPER_MODEL", "base"))
    yield

app = FastAPI(title="EchoText", lifespan=lifespan)
app.include_router(router)

@app.get("/api/health")
def health():
    return {"status": "ok"}