import json
import os
import stat
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

from support import APP, FakeEmbedder, client, index, stage

import db
import deps_builder
import files
import ingest
import llm
import projects
import query

PY = "import os\n\n\ndef hello():\n    return 1\n"


def text_of(repo_id, path):
    return client.get(f"/file/{repo_id}", params={"path": path}).json()


class Requests(unittest.TestCase):
    def test_bad_repo_ids_are_refused(self):
        for bad in ("%2e%2e", "abc", "A" * 32):
            self.assertEqual(client.delete(f"/projects/{bad}").status_code, 422)
        self.assertTrue((APP / "main.py").exists())
        with self.assertRaises(ValueError):
            ingest.clone_dir("..")

    def test_other_sites_are_refused(self):
        self.assertEqual(client.get("/projects", headers={"origin": "https://evil.example"}).status_code, 403)
        self.assertEqual(client.get("/projects", headers={"host": "evil.example"}).status_code, 421)
        self.assertEqual(client.get("/projects").status_code, 200)


class Pipeline(unittest.TestCase):
    def test_symlinks_are_not_indexed(self):
        root = Path("clones/links")
        root.mkdir()
        (root / "a.py").write_text(PY)
        (root / "notes.txt").symlink_to(APP / "main.py")
        self.assertEqual([f["rel_path"] for f in ingest.collect_files(str(root))], ["a.py"])

    def test_file_text_is_exact(self):
        code = 'x = "' + "long " * 900 + '"\n\n\nclass A:\n    y = 1\n'
        data = json.dumps([{"n": i} for i in range(2000)], indent=1)
        repo = index("t/exact", {"a.py": code, "data.json": data, "empty.txt": ""})
        self.assertEqual(text_of(repo, "a.py")["content"], code)
        self.assertEqual(text_of(repo, "data.json")["content"], data)
        self.assertIsNone(text_of(repo, "data.json")["notice"])
        self.assertEqual(text_of(repo, "empty.txt")["content"], "")
        self.assertEqual(client.get(f"/file/{repo}?path=missing.py").status_code, 404)

    def test_partial_content_says_so(self):
        repo = index("t/partial", {"a.py": PY, "a.csv": "a,b\n1,2\n3,4\n"})
        with mock.patch.object(files, "MAX_VIEWER_DATA_CHARS", 9):
            self.assertEqual(text_of(repo, "a.csv")["content"], "a,b\n1,2\n")
            self.assertIn("start of this large file", text_of(repo, "a.csv")["notice"])
            self.assertEqual(text_of(repo, "a.py")["content"], PY)
        self.assertIn("3,4", files.reconstruct_file(repo, "a.csv")["content"])
        os.remove(f"deps/{repo}_source.db")  # as for a repo indexed by an older version
        self.assertIn("Re-index", text_of(repo, "a.py")["notice"])

    def test_reindex_discards_old_diagrams_and_docs(self):
        repo = index("t/stale", {"a.py": PY})
        version = projects.generated_version(repo, "diagrams")
        for name in ("system.json", "system_flow.json", "subsystems/core.json", "onboarding/architecture.md"):
            path = Path(f"deps/{repo}_{name}")
            path.parent.mkdir(exist_ok=True)
            path.write_text("{}")
        index("t/stale", {"b.py": PY}, force=True)
        left = sorted(p.name for p in Path("deps").glob(f"{repo}_*"))
        self.assertEqual(left, [f"{repo}_deps.json", f"{repo}_files.json", f"{repo}_source.db"])
        # Work that began before the re-index can no longer write its result.
        late = Path(f"deps/{repo}_system.json")
        self.assertFalse(projects.write_generated(repo, "diagrams", version, late, "{}"))
        self.assertFalse(late.exists())

    def test_failed_reindex_keeps_everything(self):
        repo = index("t/fail", {"a.py": PY})
        for step in ("collect_files", "embed_and_store", "save_sources", "swap_in"):
            with mock.patch.object(ingest, step, side_effect=RuntimeError("boom")):
                index("t/fail", {"b.py": PY}, force=True)
            self.assertEqual(stage(repo), "error", step)
            self.assertEqual(text_of(repo, "a.py")["content"], PY)
            self.assertEqual(list(Path("deps").glob("*.new.*")), [])

    def test_incomplete_index_is_not_swapped_in(self):
        repo = index("t/incomplete", {"a.py": PY})
        real = ingest.embed_and_store

        def lose_the_index(*args, **kwargs):
            count = real(*args, **kwargs)
            db.drop_collection(kwargs["collection_name"])
            return count

        with mock.patch.object(ingest, "embed_and_store", lose_the_index):
            index("t/incomplete", {"a.py": PY}, force=True)
        self.assertEqual(stage(repo), "error")
        self.assertGreater(db.get_collection(repo).count(), 0)

    def test_empty_repo_is_still_indexed(self):
        repo = index("t/empty", {"empty.txt": ""})
        self.assertEqual(stage(repo), "done")

    def test_delete_during_the_swap_leaves_nothing(self):
        repo = index("t/ghost", {"a.py": PY})
        real = ingest.swap_in

        def delete_then_swap(*args):
            client.delete(f"/projects/{repo}")
            real(*args)

        with mock.patch.object(ingest, "swap_in", delete_then_swap):
            index("t/ghost", {"a.py": PY}, force=True)
        names = [c if isinstance(c, str) else c.name for c in db.get_client().list_collections()]
        self.assertEqual([n for n in names if n.startswith(repo)], [])
        self.assertEqual(list(Path("deps").glob(f"{repo}_*")), [])

    def test_delete_removes_a_leftover_old_index(self):
        repo = index("t/leftover", {"a.py": PY})
        db.get_or_create_collection(f"{repo}_old")
        client.delete(f"/projects/{repo}")
        self.assertFalse(db.collection_exists(f"{repo}_old"))

    def test_crash_after_the_swap_is_finished_on_startup(self):
        repo = index("t/crash1", {"a.py": PY})
        Path(f"deps/{repo}_files.new.json").write_text('["new.py"]')
        Path(f"deps/{repo}_system.json").write_text("{}")
        ingest.recover_runs()
        self.assertEqual(client.get(f"/files/{repo}").json()["files"], ["new.py"])
        self.assertFalse(Path(f"deps/{repo}_system.json").exists())

    def test_crash_before_the_swap_is_undone_on_startup(self):
        repo = index("t/crash2", {"a.py": PY})
        db.get_or_create_collection(f"{repo}_staging")
        Path(f"deps/{repo}_files.new.json").write_text('["new.py"]')
        ingest.recover_runs()
        self.assertEqual(client.get(f"/files/{repo}").json()["files"], ["a.py"])
        self.assertFalse(db.collection_exists(f"{repo}_staging"))
        self.assertEqual(list(Path("deps").glob("*.new.*")), [])

    def test_reads_survive_swaps(self):
        repo = "e" * 32

        def fill(name):
            db.get_or_create_collection(name).add(
                ids=["1"], embeddings=[[0.1, 0.2, 0.3]], documents=["x"], metadatas=[{"file_path": "m"}])

        fill(repo)
        stop, bad = threading.Event(), []

        def read():
            while not stop.is_set():
                try:
                    if not db.get_collection(repo).get()["documents"]:
                        bad.append("empty")
                except Exception as e:
                    bad.append(repr(e))

        readers = [threading.Thread(target=read) for _ in range(3)]
        with mock.patch.object(db, "OLD_INDEX_GRACE_SECONDS", 0.3):
            for t in readers:
                t.start()
            for _ in range(8):
                fill(f"{repo}_staging")
                db.swap_in(f"{repo}_staging", repo)
                db.drop_replaced_index(repo)
            stop.set()
            for t in readers:
                t.join()
        self.assertEqual(bad, [])

    @unittest.skipIf(os.name == "nt" or os.geteuid() == 0, "needs POSIX permissions")
    def test_unreadable_clone_folder_is_removed(self):
        root = Path("clones/locked")
        (root / "sub").mkdir(parents=True)
        (root / "sub" / "f").write_text("x")
        os.chmod(root / "sub", stat.S_IWRITE)
        ingest._rmtree(str(root))
        self.assertFalse(root.exists())

    @unittest.skipIf(os.name == "nt", "uses fcntl")
    def test_second_server_on_the_same_data_is_refused(self):
        code = "import db; db.lock_data_dir()"
        r = subprocess.run([sys.executable, "-c", code], cwd=APP, capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("already running", r.stderr)


class Embeddings(unittest.TestCase):
    def test_a_different_model_is_refused(self):
        repo = index("t/model", {"a.py": PY})
        self.assertEqual(db.get_collection(repo).metadata["embed_model"], "fake")
        with mock.patch.object(llm, "get_embed_adapter", lambda: (FakeEmbedder(), "other")):
            with self.assertRaisesRegex(Exception, "'fake' embedding model"):
                query._retrieve("q", [], repo, None)

    def test_scope_limits_results(self):
        repo = index("t/scope", {"src/a.py": PY, "docs/b.py": PY})
        with mock.patch.object(llm, "get_embed_adapter", lambda: (FakeEmbedder(), "fake")):
            hits = query._retrieve("q", [], repo, "src/")
            self.assertEqual({h["metadata"]["file_path"] for h in hits}, {"src/a.py"})
            self.assertEqual(query._retrieve("q", [], repo, "nowhere/"), [])


class Imports(unittest.TestCase):
    FILES = {"src/lib/x.ts", "src/a/y.js", "src/a/b/side.js", "pkg/__init__.py", "pkg/util.py", "pkg/sub/m.py"}

    def resolve(self, source, language, rel_path):
        Path("import_case").write_text(source)
        found = deps_builder._extract_imports("import_case", language)
        return set(deps_builder._resolve_imports(found, rel_path, self.FILES))

    def test_import_forms(self):
        ts = 'import q from "../../lib/x"; import y from "../y.js"; import "./side"; import z from "../../../../etc/x"'
        self.assertEqual(self.resolve(ts, "typescript", "src/a/b/c.ts"),
                         {"src/lib/x.ts", "src/a/y.js", "src/a/b/side.js"})
        self.assertEqual(self.resolve("from .. import util", "python", "pkg/sub/m.py"),
                         {"pkg/__init__.py", "pkg/util.py"})


if __name__ == "__main__":
    unittest.main()
