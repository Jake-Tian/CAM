import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
STAGES = ("preprocessing/download_hf_frames.py", "process_full_video.py", "reason.py")
FAKE_STAGE = """\
import argparse
import os
import sys
import time
from pathlib import Path

stage = Path(sys.argv[0]).name
if stage == "reason.py":
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    video = parser.parse_args().video
else:
    video = sys.argv[1]

log = Path("calls")
with log.open("a") as out:
    out.write(f"{video} {stage}\\n")

if os.environ.get("FAIL_AT") == f"{video}/{stage}":
    sys.exit(1)

if stage == "download_hf_frames.py":
    deadline = time.monotonic() + 5
    while log.read_text().count(stage) < int(os.environ["EXPECTED_WORKERS"]):
        if time.monotonic() >= deadline:
            sys.exit("Timed out waiting for parallel downloads")
        time.sleep(0.01)
"""


class WebLauncherTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ids = ["Efk3K4epEzg", "-wzFQKrEDaM", "b", "c", "d"]
        (self.root / "first_100_videos.txt").write_text("\n".join(self.ids))
        (self.root / "data").mkdir()
        (self.root / "data/web_100.json").write_text(json.dumps(dict.fromkeys(self.ids)))
        shutil.copy(ROOT / "run_video_pipeline.sh", self.root)
        (self.root / "python").symlink_to(sys.executable)
        for stage in STAGES:
            path = self.root / stage
            path.parent.mkdir(exist_ok=True)
            path.write_text(FAKE_STAGE)

    def launch(self, workers, *args, jobs=None, fail_at=""):
        env = dict(os.environ, PATH=str(self.root) + os.pathsep + os.environ["PATH"],
                   EXPECTED_WORKERS=str(workers), FAIL_AT=fail_at)
        env.pop("MAX_PARALLEL_JOBS", None)
        if jobs is not None:
            env["MAX_PARALLEL_JOBS"] = str(jobs)
        return subprocess.run(["bash", self.root / "run_video_pipeline.sh", *args],
                              cwd=self.root, env=env, capture_output=True, text=True, timeout=20)

    def check_run(self, selected, workers, *args, jobs=None):
        result = self.launch(workers, *args, jobs=jobs)
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = [line.split() for line in (self.root / "calls").read_text().splitlines()]
        self.assertEqual({video for video, _ in calls}, set(selected))
        for video in selected:
            self.assertEqual([stage for name, stage in calls if name == video],
                             [Path(stage).name for stage in STAGES])
        active = peak = 0
        for _, stage in calls:
            if stage == "download_hf_frames.py":
                active += 1
                peak = max(peak, active)
            elif stage == "reason.py":
                active -= 1
        self.assertEqual(peak, workers)

    def test_full_benchmark_runs_qa_once_with_four_workers(self):
        self.check_run(self.ids, 4)

    def test_subset_runs_each_selected_id_once_with_two_workers(self):
        first, second = self.ids[:2]
        self.check_run([first, second], 2, first, second, first, jobs=2)

    def test_one_video_with_a_leading_dash(self):
        self.check_run([self.ids[1]], 1, self.ids[1])

    def test_failure_in_full_or_partial_batch_reaches_launcher(self):
        cases = [
            (self.ids[0], "download_hf_frames.py", "Download failed"),
            (self.ids[2], "process_full_video.py", "Graph memory building failed"),
            (self.ids[-1], "reason.py", "Reasoning failed"),
        ]
        for video, stage, message in cases:
            with self.subTest(video=video):
                (self.root / "calls").unlink(missing_ok=True)
                result = self.launch(2, jobs=2, fail_at=f"{video}/{stage}")
                self.assertEqual(result.returncode, 1)
                self.assertIn(f"[{video}] {message}", result.stderr)
                self.assertNotIn("Pipeline complete.", result.stdout)
                for other in self.ids:
                    if other != video:
                        self.assertIn(f"[{other}] Done", result.stdout)
