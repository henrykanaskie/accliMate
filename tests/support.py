"""Loads the app from a temporary copy, so tests never touch app/chroma_data, app/deps
or app/.env. Model downloads and model calls are replaced with stand-ins."""
import atexit
import glob
import os
import shutil
import sys
import tempfile
from pathlib import Path
from unittest import mock

_SOURCE = Path(__file__).resolve().parent.parent / "app"
APP = Path(tempfile.mkdtemp(prefix="acclimate-test-")).resolve() / "app"
atexit.register(shutil.rmtree, APP.parent, ignore_errors=True)

APP.mkdir()
for _path in glob.glob(str(_SOURCE / "*.py")):
    shutil.copy(_path, APP)
shutil.copytree(_SOURCE / "static", APP / "static")
(APP / "clones").mkdir()
(APP / "deps").mkdir()

for _key in [k for k in os.environ if k.endswith("_API_KEY") or k.startswith("LLM_API_KEY")]:
    del os.environ[_key]
os.environ["ANONYMIZED_TELEMETRY"] = "False"
sys.path.insert(0, str(APP))
sys.dont_write_bytecode = True

with mock.patch("sentence_transformers.CrossEncoder"):
    import main  # noqa: E402  (changes the working directory to APP)

import db  # noqa: E402
import ingest  # noqa: E402
import progress  # noqa: E402
import query  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

db.OLD_INDEX_GRACE_SECONDS = 0
query._reranker.predict = lambda pairs: [1.0] * len(pairs)
client = TestClient(main.app, base_url="http://localhost:8000")
VECTOR = [0.1, 0.2, 0.3]


class FakeEmbedder:
    def get_text_embedding_batch(self, texts):
        return [VECTOR for _ in texts]

    def embed(self, text):
        return VECTOR


class FakeLLM:
    """Answers each prompt with `reply(prompt)`."""

    def __init__(self, reply):
        self.reply = reply

    def complete(self, prompt):
        return self.reply(prompt)


def index(url, files, **request):
    """Index a repo made of {path: text} through the real route and pipeline."""

    def clone(_url, repo_id):
        root = Path(ingest.clone_dir(repo_id))
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir()
        for path, text in files.items():
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_text(text, encoding="utf-8")
        return str(root)

    with mock.patch.object(ingest, "clone_repo", clone), \
            mock.patch.object(ingest, "_get_embed_model", lambda: (FakeEmbedder(), "fake")):
        response = client.post("/index", json={"repo_url": f"https://github.com/{url}", **request})
    assert response.status_code == 200, response.text
    return response.json()["repo_id"]


def stage(repo_id):
    return progress.get_progress(repo_id).stage
