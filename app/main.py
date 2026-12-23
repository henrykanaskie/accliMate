import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

_APP_DIR = Path(__file__).resolve().parent
os.chdir(_APP_DIR)
load_dotenv(_APP_DIR / ".env")

from request_guard import RequestGuard

app = FastAPI(title="AccliMate")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000"],
    allow_methods=["*"],
    allow_headers=["*"],
)
# Added last so it runs first, on every route including the static files.
app.add_middleware(RequestGuard)


@app.get("/health")
def health():
    return {"status": "ok"}


from db import lock_data_dir
lock_data_dir()

# Import and include routers once each module is implemented
from ingest import recover_runs, router as ingest_router
from files import router as files_router
from query import router as query_router
from trace import router as trace_router
from system import router as system_router
from onboarding import router as onboarding_router
from projects import router as projects_router
from agent import router as agent_router

# Finish or undo index runs that a crash interrupted
recover_runs()

app.include_router(ingest_router)
app.include_router(files_router)
app.include_router(query_router)
app.include_router(trace_router)
app.include_router(system_router)
app.include_router(onboarding_router)
app.include_router(projects_router)
app.include_router(agent_router)

app.mount(
    "/",
    StaticFiles(directory=str(_APP_DIR / "static"), html=True),
    name="static",
)

if __name__ == "__main__":
    import uvicorn

    # Exclude dirs from reload watcher — otherwise `git clone` during POST /index
    # touches thousands of files and restarts the server mid-request.
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
    )
