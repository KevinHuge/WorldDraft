# Primer · First-frame hints

Qwen reads `target_prompt.txt` and examines frames 0, 20, 40, 60, and 80 to identify objects by shape and motion. Primer draws corner marks and dashed lines on frame 0 to show the requested colors and textures. It verifies that the decoded pixels in frames 1–80 remain unchanged.

[System prompt](primer_system.txt) · [Tool protocol](tool_protocol.txt) · [Settings](settings.json)

## Setup

Run all commands from the repository root. The client uses Python 3.12 on Linux or macOS. The offline tests use a synthetic draft and mock Qwen replies.

```bash
python3.12 -m venv Primer/.venv
source Primer/.venv/bin/activate
python -m pip install -r Primer/requirements.txt
python -m unittest discover -s Primer -p 'test_engine.py' -v
```

## Start Qwen

In a second terminal on a GPU machine, download [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B) with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) and serve it with [vLLM](https://docs.vllm.ai/en/latest/configuration/engine_args/).

```bash
python3.12 -m venv Primer/.service
source Primer/.service/bin/activate
python -m pip install vllm huggingface_hub
hf download Qwen/Qwen3.5-27B --local-dir Primer/models/Qwen3.5-27B
vllm serve Primer/models/Qwen3.5-27B --served-model-name Qwen/Qwen3.5-27B \
  --host 127.0.0.1 --port 8000
```

## Annotate a draft

After [downloading the drafts](../data/README.md), run the [excavator example](../README.md) in the client terminal. Use a new output directory for the first run.

```bash
python Primer/primer.py prepare --drafts data/drafts --out results/primer --cases B05 --cells P1_AC
python Primer/primer.py verify  --drafts data/drafts --out results/primer --cases B05 --cells P1_AC
```

`prepare` connects to `http://127.0.0.1:8000/v1` by default. Use `--base-url` for another endpoint. `verify` replays the saved replies offline.

Open `results/primer/B05/P1_AC/primer.png` to inspect the first frame. The same folder contains the overlay (`primer.svg`), annotated draft (`primer.mp4`), and annotation record (`annotation.json`).

## Inputs

```text
data/drafts/B05/
├── target_prompt.txt
└── B05_P1_AC/
    ├── B05_P1_AC.mp4
    └── preprocessing.json
```

The nine drafts of a scene share one UTF-8 target prompt. Primer checks each color and texture quote against the original text. Drafts must be 832 × 480, 16 fps, 81 frames, YUV420P, with timestamps starting at zero.

<details>
<summary>Create missing metadata for a local draft</summary>

WorldDraft includes `preprocessing.json`. If your local draft lacks it, this example creates the file without overwriting an existing one.

```bash
python - <<'PY'
import json
from hashlib import sha256
from pathlib import Path

d = Path("data/drafts/B05/B05_P1_AC")
text = (d.parent / "target_prompt.txt").read_text(encoding="utf-8").strip()
meta = dict(case="B05", cell=d.name, frames=81, fps=16,
            draft_sha256=sha256((d / (d.name + ".mp4")).read_bytes()).hexdigest(),
            prompt_sha256=sha256(text.encode("utf-8")).hexdigest())
with (d / "preprocessing.json").open("x", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
PY
```

</details>

Annotation records and model replies may quote the prompt. Git ignores the data, model, and output directories used here.
