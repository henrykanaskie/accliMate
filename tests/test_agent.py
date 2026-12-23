import json
import time
import unittest
from unittest import mock

from support import client, index

import agent
import llm


def events(response):
    return [json.loads(line) for line in response.text.splitlines()]


class Tools(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo = index("a/one", {
            ".github/ci.yml": "on: push\n", "src/a.py": "x = 1\n", "slow.txt": "found it\n" + "a" * 60 + "!\n"})
        cls.other = index("a/two", {"BETA.py": "y = 2\n"})

    def run_tool(self, repo, name, **args):
        return agent._run_tool_cached(repo, name, args, agent._build_tools(repo))

    def test_results_belong_to_one_repo(self):
        self.assertIn("src", self.run_tool(self.repo, "directory_tree"))
        self.assertIn("BETA.py", self.run_tool(self.other, "directory_tree"))

    def test_cache_is_bounded(self):
        with mock.patch.object(agent, "TOOL_CACHE_MAX_ENTRIES", 3), mock.patch.dict(agent._tool_cache, clear=True):
            for i in range(6):
                self.run_tool(self.repo, "grep", pattern=f"x{i}")
            self.assertEqual(len(agent._tool_cache), 3)

    def test_dot_folders_are_found(self):
        for path in (".github/ci.yml", "./.github/ci.yml", "/.github/ci.yml"):
            self.assertIn("on: push", self.run_tool(self.repo, "read_file", path=path))
        self.assertIn("no files import", self.run_tool(self.repo, "find_references", file_path=".github/ci.yml"))
        self.assertIn("ci.yml", self.run_tool(self.repo, "list_files", directory="./.github/"))

    def test_grep_finds_lines_and_reports_bad_patterns(self):
        self.assertEqual(self.run_tool(self.repo, "grep", pattern="X =", path_glob="*.py"), "src/a.py:1: x = 1")
        self.assertIn("invalid regex", self.run_tool(self.repo, "grep", pattern="("))

    def test_grep_gives_up_on_runaway_patterns(self):
        start = time.monotonic()
        with mock.patch.object(agent, "GREP_LINE_TIMEOUT_SECONDS", 0.2):
            result = self.run_tool(self.repo, "grep", pattern=r"(a|aa)+$")
            self.assertIn("ERROR: search took too long", result)
            partial = self.run_tool(self.repo, "grep", pattern=r"found it|(a|aa)+$")
        self.assertLess(time.monotonic() - start, 5)
        self.assertIn("slow.txt:1: found it", partial)


class Answers(unittest.TestCase):
    def test_line_ranges_are_citations(self):
        self.assertEqual(llm.extract_citations("[a.py:42-78] and [b.py:3]"), [
            {"file_path": "a.py", "start_line": 42, "end_line": 78},
            {"file_path": "b.py", "start_line": 3, "end_line": 3},
        ])

    def test_invented_paths_are_removed_with_or_without_a_range(self):
        repo = index("a/cite", {".github/ci.yml": "on: push\n"})
        answer = "ok [.github/ci.yml:1-2] bad [fake.py:1-9] [fake.py:4]"
        text, citations = agent._finalize_agent_answer(answer, repo)
        self.assertNotIn("fake.py", text)
        self.assertEqual([c["file_path"] for c in citations], [".github/ci.yml"])

    def test_failures_end_the_stream_with_an_error(self):
        repo = index("a/errors", {"a.py": "x = 1\n"})
        # No API key is set here, for a normal question and for an overview one.
        for question in ("where is the parser defined", "hi"):
            last = events(client.post("/agent", json={"repo_id": repo, "question": question}))[-1]
            self.assertEqual(last["type"], "error")
            self.assertIn("No API key", last["message"])
        with mock.patch.object(agent, "_retrieve_fast", side_effect=RuntimeError("no model")):
            last = events(client.post("/agent", json={"repo_id": repo, "question": "what does this repo do"}))[-1]
        self.assertEqual((last["type"], "no model" in last["message"]), ("error", True))


if __name__ == "__main__":
    unittest.main()
