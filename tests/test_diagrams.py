import inspect
import json
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from support import FakeLLM, client, index

import onboarding
import projects
import system

FILES = {"core/a.py": "x = 1\n", "web/b.py": "y = 2\n"}


def overview(label="First"):
    return json.dumps({"architecture": {}, "edges": [], "components": [
        {"id": "core", "label": label, "is_subsystem": True, "root_paths": ["core"]}]})


DETAIL = json.dumps({"components": [{"id": "part", "label": "Part"}], "edges": []})


def replies(top=overview(), detail=DETAIL):
    return FakeLLM(lambda prompt: detail if "ONE SUBSYSTEM" in prompt else top)


class Diagrams(unittest.TestCase):
    def setUp(self):
        self.repo = index(f"d/{self._testMethodName}", FILES)

    def use(self, model):
        return mock.patch.object(system, "get_llm", lambda role="qa": model)

    def subsystem(self, tab="system"):
        """Poll as the page does, until the request settles."""
        for _ in range(200):
            r = client.get(f"/{tab}/{self.repo}/subsystem/core")
            if r.status_code != 202:
                return r
            time.sleep(0.02)
        self.fail("subsystem never settled")

    def test_failed_subsystem_can_be_retried(self):
        with self.use(replies(detail="not json")):
            self.assertEqual(client.get(f"/system/{self.repo}").status_code, 200)
            self.assertEqual(self.subsystem().status_code, 502)
        self.assertFalse(system._subsystem_path(self.repo, "core").exists())
        with self.use(replies()):
            for tab in ("system", "system_flow"):
                r = self.subsystem(tab)
                self.assertEqual((r.status_code, r.json()["components"][0]["id"]), (200, "part"))

    def test_failure_saved_by_an_older_version_is_ignored(self):
        with self.use(replies()):
            client.get(f"/system/{self.repo}")
            self.subsystem()
            system._subsystem_path(self.repo, "core").write_text('{"components": [], "error": "x"}')
            self.assertEqual(self.subsystem().json()["components"][0]["id"], "part")

    def test_failed_regenerate_keeps_the_old_diagram(self):
        with self.use(replies()):
            client.get(f"/system/{self.repo}")
            self.subsystem()
        no_key = mock.patch.object(system, "get_llm", side_effect=RuntimeError("No API key"))
        for tab in ("system", "system_flow"):
            with no_key, self.assertRaises(RuntimeError):
                client.post(f"/{tab}/{self.repo}/regenerate")
            with self.use(replies(top="broken")):
                self.assertEqual(client.post(f"/{tab}/{self.repo}/regenerate").status_code, 502)
            self.assertIn("First", client.get(f"/{tab}/{self.repo}").text)
            self.assertEqual(self.subsystem().status_code, 200)

    def test_regenerate_replaces_overview_and_details(self):
        with self.use(replies()):
            client.get(f"/system/{self.repo}")
            self.subsystem()
        with self.use(replies(overview("Second"), DETAIL.replace("part", "new_part"))):
            self.assertIn("Second", client.post(f"/system_flow/{self.repo}/regenerate").text)
            self.assertEqual(self.subsystem().json()["components"][0]["id"], "new_part")

    def test_reindex_during_generation_drops_the_result(self):
        def reply(prompt):
            index(f"d/{self._testMethodName}", FILES, force=True)
            return overview()

        with self.use(FakeLLM(reply)):
            self.assertEqual(client.get(f"/system/{self.repo}").status_code, 409)
        self.assertFalse(Path(f"deps/{self.repo}_system.json").exists())

    def test_two_tabs_share_one_generation(self):
        calls = []

        def reply(prompt):
            if "ONE SUBSYSTEM" in prompt:
                return DETAIL
            calls.append(1)
            time.sleep(0.3)
            return overview()

        with self.use(FakeLLM(reply)):
            tabs = [threading.Thread(target=client.get, args=(f"/{t}/{self.repo}",)) for t in ("system", "system_flow")]
            for t in tabs:
                t.start()
            for t in tabs:
                t.join()
            self.subsystem()
        self.assertEqual(len(calls), 1)

    def test_subsystem_ids_stay_inside_their_folder(self):
        for sid in ("../projects", "/abs/x", "a/b", ".."):
            self.assertEqual(system._subsystem_path(self.repo, sid).parent, system._subsystem_dir(self.repo))


class Onboarding(unittest.TestCase):
    MAP = json.dumps({"nodes": [{"id": "core", "name": "Core", "files": ["core/a.py"]}], "edges": []})

    def test_regenerate_runs_off_the_event_loop(self):
        repo = index("o/docs", FILES)
        self.assertFalse(inspect.iscoroutinefunction(onboarding.post_onboarding))
        with mock.patch.object(onboarding, "get_llm", lambda role: FakeLLM(lambda p: self.MAP)):
            r = client.post(f"/onboarding/{repo}")
        self.assertEqual((r.status_code, r.json()["phase"]), (200, "rich"))

    def test_outdated_docs_are_not_written(self):
        repo = index("o/outdated", FILES)
        real = onboarding._sample_chunks_for_system

        def sample_then_reindex(repo_id):
            chunks = real(repo_id)
            projects.purge_generated(repo_id, "onboarding")
            return chunks

        with mock.patch.object(onboarding, "get_llm", lambda role: FakeLLM(lambda p: self.MAP)), \
                mock.patch.object(onboarding, "_sample_chunks_for_system", sample_then_reindex):
            self.assertEqual(client.post(f"/onboarding/{repo}").status_code, 502)
        self.assertFalse(onboarding._onboarding_dir(repo).exists())


if __name__ == "__main__":
    unittest.main()
