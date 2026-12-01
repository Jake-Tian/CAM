import io
import json
import os
import pickle
import sys
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import httpx
from langchain_core.messages import AIMessage

from classes.hetero_graph import HeteroGraph
from utils.general import extract_choice_from_content


OPTIONS = {"A": "Car horns", "B": "Birds chirping", "C": "People talking", "D": "Music"}


class ChoiceScoringTest(unittest.TestCase):
    def test_clear_choices(self):
        for raw in (
            "B\n", "(b).", "**Final answer:** (Ｂ)", "The answer is B.",
            "Option B: Birds chirping", "[B] Birds chirping", "Birds   chirping.",
            "I can hear birds in the clip.\nFinal answer: B",
            "I hear birds. The final answer is B.",
            "I hear birds.\nFinal answer:\nB", "The correct option is B.",
            '```json\n{"answer":"B"}\n```',
            [{"type": "reasoning", "text": "A"}, {"type": "text", "text": "B"}],
        ):
            with self.subTest(raw=raw):
                self.assertEqual(extract_choice_from_content(raw, OPTIONS), "B")

    def test_ambiguous_and_contradictory_answers(self):
        for raw in (
            "", None, "A or B", "B/C", "B?", "Not B", "I am undecided", "I cannot tell.",
            "The birds", "Answer: E", "Answer: A\nFinal answer: B",
            "A\nB", "B. People talking", "A. Car horns\nB. Birds chirping",
            "```A\nB\n```", "I choose C. Final answer: B",
            '{"answer":"C","answer":"B"}', [{"type": "reasoning", "text": "B"}],
            [{"type": "text", "text": "C"}, {"type": "text", "text": "B"}],
        ):
            with self.subTest(raw=raw):
                self.assertIsNone(extract_choice_from_content(raw, OPTIONS))
        self.assertIsNone(extract_choice_from_content("Music", {**OPTIONS, "A": "Music."}))
        self.assertIsNone(extract_choice_from_content("D", {"A": "One", "B": "Two"}))
        for raw in (".5", "B) -5", "B -5"):
            self.assertIsNone(extract_choice_from_content(raw, {"A": "1", "B": "5"}))

    def test_last_round_requests_one_letter_and_falls_back_on_format_rejection(self):
        with patch.dict(os.environ, OPENAI_API_KEY="offline", OPENAI_BASE_URL="https://offline.invalid/v1",
                        LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false"):
            import reason
            from utils import langchain_helper

            for fallback, raw, expected in (
                (False, '{"answer":"B"}', "B"), (True, "Option B", "B"), (True, "A or B", None),
            ):
                requests = []

                def reply(request, **kwargs):
                    payload = json.loads(request.content)
                    requests.append(payload)
                    if fallback and "response_format" in payload:
                        return httpx.Response(400, request=request, json={
                            "error": {"message": "Unsupported response_format", "param": "response_format"}})
                    return httpx.Response(200, request=request, json={
                        "id": "offline", "object": "chat.completion", "created": 1, "model": "offline",
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": raw}}],
                    })

                with (self.subTest(fallback=fallback, raw=raw), redirect_stdout(io.StringIO()),
                      patch.object(langchain_helper, "MAX_SEARCH_ROUNDS", 1),
                      patch.object(httpx.Client, "send", side_effect=reply)):
                    row = reason.reason(HeteroGraph(), "v", "What can be heard?", OPTIONS)
                    self.assertEqual(row["final_answer"], expected)
                    fmt = requests[0]["response_format"]["json_schema"]
                    self.assertIs(fmt["strict"], True)
                    self.assertEqual(fmt["schema"]["properties"]["answer"]["enum"], list("ABCD"))
                    self.assertEqual(len(requests), 2 if fallback else 1)
                    if fallback:
                        self.assertNotIn("response_format", requests[1])
                        self.assertEqual(requests[0]["messages"], requests[1]["messages"])

    def test_pipeline_grades_only_the_selected_option(self):
        with patch.dict(os.environ, OPENAI_API_KEY="offline", OPENAI_BASE_URL="https://offline.invalid/v1",
                        LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false"):
            import reason
            from utils import langchain_helper

            with tempfile.TemporaryDirectory() as root, chdir(root), redirect_stdout(io.StringIO()):
                Path("data/graphs").mkdir(parents=True)
                Path("data/graphs/v.pkl").write_bytes(pickle.dumps(HeteroGraph()))
                question = {"video_id": "v", "question_text": "What can be heard?",
                            "options": OPTIONS, "correct_answer": "B"}
                Path("data/questions.jsonl").write_text(json.dumps(question))
                for replies, chosen, correct in (
                    (["B\n"], "B", True),
                    (["C. People talking"], "C", False),
                    (["A or B", "A or B"], None, False),
                    (["I need to check.", "Final answer: (B)"], "B", True),
                ):
                    with self.subTest(replies=replies), patch.object(langchain_helper, "model") as model, \
                         patch.object(sys, "argv", ["reason.py", "v"]):
                        agent = model.bind_tools.return_value
                        agent.invoke.side_effect = [AIMessage(content=s) for s in replies]
                        reason.main()
                        row = json.loads(Path("data/reasoning/v.json").read_text())["1"]
                        self.assertEqual(row["final_answer"], chosen)
                        self.assertIs(row["evaluate_correct"], correct)
                        self.assertEqual(row["rounds"][-1]["content"], replies[-1])
                        self.assertEqual(agent.invoke.call_count, len(replies))
                        model.invoke.assert_not_called()
