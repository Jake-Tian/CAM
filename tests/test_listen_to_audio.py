import base64
import io
import json
import os
import tempfile
import unittest
import wave
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np

from classes.hetero_graph import HeteroGraph
from utils.search_tools import get_tools


class ListenToAudioTest(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(chdir(root))
        self.enterContext(patch.object(tempfile, "tempdir", root))
        self.enterContext(patch.dict(os.environ, OPENAI_API_KEY="offline",
                                     OPENAI_BASE_URL="https://offline.invalid/v1",
                                     LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false"))
        os.environ.pop("CAM_AUDIO_MODEL", None)
        self.source = Path("data/audio/vlog.wav")
        self.source.parent.mkdir(parents=True)
        rate = 8000
        # Place one second of a 440 Hz tone at t=16s in an otherwise silent track.
        samples = np.zeros(46 * rate, dtype="<i2")
        samples[16 * rate:17 * rate] = 10000 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)
        with wave.open(str(self.source), "wb") as wav:
            wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            wav.writeframes(samples.tobytes())

        self.question = "What background sound can be heard?"
        tools = get_tools(HeteroGraph(), "vlog", self.question)
        self.listen = next(tool for tool in tools if tool.name == "listen_to_audio")
        self.requests = []
        self.http = self.enterContext(patch.object(httpx.Client, "send", side_effect=self.reply))

    def reply(self, request, **kwargs):
        self.requests.append(request)
        return httpx.Response(200, request=request, json={
            "id": "offline", "object": "chat.completion", "created": 1, "model": "offline",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "A tone is audible."}}],
        })

    def test_sends_non_speech_audio_from_the_selected_window(self):
        for clip, start, end, model in [(1, 0, 45, "gpt-audio-1.5"), (2, 15, 46, "custom-audio")]:
            with self.subTest(clip=clip):
                if clip == 2:
                    os.environ["CAM_AUDIO_MODEL"] = model
                result = self.listen.invoke({"clip_id": clip})
                self.assertIn("A tone is audible.", result)
                self.assertIn(f"{start:.1f}s to {end:.1f}s", result)
                self.assertEqual(len(self.requests), clip)
                request = self.requests[-1]
                self.assertEqual(request.url.path, "/v1/chat/completions")
                payload = json.loads(request.content)
                self.assertEqual(payload["model"], model)
                self.assertEqual(payload["modalities"], ["text"])
                message = next(m for m in payload["messages"] if m["role"] == "user")
                parts = {p["type"]: p for p in message["content"]}
                self.assertIn(self.question, parts["text"]["text"])
                audio = parts["input_audio"]["input_audio"]
                self.assertEqual(audio["format"], "wav")
                wav_data = base64.b64decode(audio["data"], validate=True)
                with wave.open(io.BytesIO(wav_data)) as wav:
                    rate = wav.getframerate()
                    self.assertAlmostEqual(wav.getnframes() / rate, end - start, delta=0.03)
                    self.assertEqual(wav.getsampwidth(), 2)
                    wav.setpos(rate // 2)
                    self.assertFalse(any(wav.readframes(rate // 4)))
                    wav.setpos((16 - start) * rate + rate // 4)
                    tone = np.frombuffer(wav.readframes(rate // 4), dtype="<i2")
                    self.assertGreater(int(tone.max()), 1000)
                self.assertEqual(list(Path(".").rglob("*.wav")), [self.source])

    def test_missing_audio_and_invalid_clip_ids_make_no_request(self):
        for clip, message in [(0, "start at 1"), (3, "outside")]:
            with self.subTest(clip=clip):
                self.assertIn(message, self.listen.invoke({"clip_id": clip}))
                self.assertFalse(self.requests)
        self.source.unlink()
        self.assertIn("not found", self.listen.invoke({"clip_id": 1}).lower())
        self.assertFalse(self.requests)

    def test_audio_endpoint_error_is_visible_to_the_agent(self):
        def reject(request, **kwargs):
            return httpx.Response(400, request=request, json={"error": {"message": "Unsupported audio"}})

        self.http.side_effect = reject
        result = self.listen.invoke({"clip_id": 1})
        self.assertIn("Unsupported audio", result)
        self.assertEqual(list(Path(".").rglob("*.wav")), [self.source])
