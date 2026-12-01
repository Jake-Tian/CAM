# CAM on M3-Bench-web

CAM builds a memory graph from Web video clips and uses it to answer open-ended questions. The agent can search actions, dialogue, appearance and on-screen text (OCR), inspect nearby clips, and revisit the frames. The paper reports **69.3% accuracy** on the 100-video Web subset. [Paper, Table 1](https://arxiv.org/html/2609.06504v1#S4.T1) · [CAM project](https://github.com/Jake-Tian/CAM)

## Quick start

1. **Check out the Web branch and create the Conda environment**

   ```bash
   git clone --branch Web https://github.com/Jake-Tian/CAM.git CAM-Web
   cd CAM-Web
   conda create -n cam-web python=3.11 pip -y
   conda activate cam-web
   pip install -r requirements.txt
   ```

2. **Set your API key**

   ```bash
   export OPENAI_API_KEY="your-api-key"
   ```

   The paper configuration uses GPT-5.2 for graph construction, QA and judging, and `text-embedding-3-small` for retrieval. These calls are metered. For a compatible endpoint, set `OPENAI_BASE_URL`. Set `CAM_MODEL` to try another generation model. The frame downloader reads `HF_TOKEN` if provided. [Pre-extracted Web frames](https://huggingface.co/datasets/JakeTian/M3-web)

3. **Run one video or the full benchmark**

   For one video, run

   ```bash
   bash run_video_pipeline.sh Efk3K4epEzg
   ```

   With no arguments, the script processes all 100 videos (336 questions), with up to four videos in parallel. [Video IDs](first_100_videos.txt)

   ```bash
   bash run_video_pipeline.sh
   ```

   For a subset, pass the video IDs. This example runs two videos in parallel. Set `MAX_PARALLEL_JOBS=1` for a sequential run.

   ```bash
   MAX_PARALLEL_JOBS=2 bash run_video_pipeline.sh Efk3K4epEzg 4A8orzGYQRI
   ```

Each selected video runs once. CAM downloads its frames, builds one graph, then answers and scores its questions. Character summaries update after 50 new incident edges and relationship summaries after 30 new shared edges. A final pass considers characters with at least 10 edges and pairs of those characters with at least 3 shared edges. [Web questions](data/web_100.json) · [Abstraction settings](utils/abstraction_config.py)

## Outputs

| Path | Contents |
| --- | --- |
| `data/graphs/<video>.pkl` | Graph memory used for QA |
| `data/memorization/<video>.json` | Clip observations, OCR and memorization token counts |
| `data/reasoning/<video>.json` | Answers, tool calls, judge verdicts and reasoning token counts by question ID |
| `data/logs/` | Per-video memorization and QA logs. Set `HVM_VERBOSE=1` to mirror details to the terminal. |

The launcher removes downloaded frames after processing each video. To repeat QA with a saved graph, download its frames again so the agent can revisit clips.

```bash
python preprocessing/download_hf_frames.py Efk3K4epEzg
python reason.py Efk3K4epEzg
```

To combine per-video outputs into benchmark-wide JSON files, run `python scripts/data/reorganize_outputs.py`.
