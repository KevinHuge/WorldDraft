<div align="center">

<img src="assets/worlddraft-logo.png" width="380" alt="WorldDraft">

## If Code Builds the World, Can Video Models Just Render It?

[![Paper](assets/badges/paper.svg)](https://arxiv.org/abs/2611.16217)
[![Project Page](assets/badges/project.svg)](https://haroldchen19.github.io/WorldDraft-site/)
[![Dataset](assets/badges/dataset.svg)](https://huggingface.co/datasets/KevinHuge/WorldDraft)
[![Leaderboard](assets/badges/leaderboard.svg)](https://haroldchen19.github.io/WorldDraft-site/#leaderboard)
[![Submit Results](assets/badges/submit.svg)](https://github.com/KevinHuge/WorldDraft/issues/new?template=leaderboard.yml)

</div>

**WorldDraft** benchmarks draft-to-video rendering. A draft video defines the geometry, motion, events, and camera path. A text prompt describes how the scene should look.

[![An excavator loads a blue truck in the draft. LynnReal-Omni 1.0 and Seedance 2.5 render the truck in orange as requested.](assets/excavator.webp)](https://haroldchen19.github.io/WorldDraft-site/?case=B05&cell=P1_AC&view=models#exhibition)

<p align="center"><em>Can the model turn the truck orange and keep the bucket on the same path?</em><br>
<a href="https://haroldchen19.github.io/WorldDraft-site/?case=B05&amp;cell=P1_AC&amp;view=models#exhibition">Compare all 12 models on this scene</a></p>

## 📌 News

- **Jan 02, 2027** · 🎉 [GWM-Elysium-v1](https://opengwm.github.io/GWM-Elysium-v1/) (33B) takes the lead on the [leaderboard](https://haroldchen19.github.io/WorldDraft-site/#leaderboard) with **67.45** overall. Congrats!
- **Jan 02, 2027** · [Primer code](Primer/) released.
- **Dec 24, 2026** · [PixRenderer](https://arxiv.org/abs/2612.41443) (5B) reports **60.38** overall on the [leaderboard](https://haroldchen19.github.io/WorldDraft-site/#leaderboard).
- **Dec 8, 2026** · 🎉 [LynnReal-Omni 2.0](https://arxiv.org/html/2612.11071v1#S6.T4) tops the [leaderboard](https://haroldchen19.github.io/WorldDraft-site/#leaderboard) with a verified **66.81** overall. Congrats!
- **Nov 13, 2026** · [WorldDraft paper](https://arxiv.org/abs/2611.16217) released.
- **Nov 11, 2026** · [Dataset](https://huggingface.co/datasets/KevinHuge/WorldDraft) and [evaluation code](eval/) released.

## 🌍 Benchmark

**48 executable worlds · 6 challenge categories · 432 draft–prompt pairs**

Each world has nine drafts. We vary the level of detail (abstract, simulation, previs) and the draft’s appearance (neutral, aligned, conflicting) while keeping the motion and target prompt fixed.

![Six challenges, from multi-entity orchestration to hybrid interactions, and the nine draft conditions for one amusement park scene.](assets/overview.webp)

| Component | Weight | What it measures |
| --- | ---: | --- |
| Rendering Performance | 50% | World preservation, prompt fidelity, visual quality, and appearance persistence. |
| Granularity Gains | 25% | Change in scores from abstract to previs with neutral draft colors. |
| Conflict Robustness | 25% | Adherence to the prompt when draft colors conflict with it. |

[Metric definitions](eval/README.md#metrics) · [Scoring formulas](eval/docs/metrics.md#10-aggregation) · [Data and ground truth](eval/docs/data.md)

## 🚀 Evaluate your model

**1. Download the [drafts and ground truth](data/README.md).** The script uses the Hugging Face CLI (`hf`). Add `--with-scenes` to include the Blender files.

```bash
git clone https://github.com/KevinHuge/WorldDraft.git
cd WorldDraft
bash eval/download_data.sh
```

**2. Render each world’s nine drafts with its target prompt.** Save one video per draft, as in the excavator example above.

```text
Draft    data/drafts/B05/B05_P1_AC/B05_P1_AC.mp4
Prompt   data/drafts/B05/target_prompt.txt
Output   videos/my_model/B05/P1_AC/output.mp4
```

**3. Run the evaluation.** Set up the [GPU environments and weights](eval/USAGE.md#1-environments) and register `my_model` in [`models.yaml`](eval/configs/models.yaml) with the transform applied to the draft. We score the first five seconds of each video.

```bash
bash eval/eval.sh --videos videos \
  --models my_model --out eval/results/my_model
```

Find the scores in `eval/results/my_model/report/tables/composite.csv`. See the [evaluation guide](eval/USAGE.md) for individual stages, GPU options, and report files.

## 🏆 Leaderboard

[![Overall and per-category scores for the 12 models evaluated in the WorldDraft paper.](assets/performance.webp)](https://haroldchen19.github.io/WorldDraft-site/#leaderboard)

<div align="center">

*Original paper results · 12 models*<br>
[Latest leaderboard](https://haroldchen19.github.io/WorldDraft-site/#leaderboard) · **[Submit results](https://github.com/KevinHuge/WorldDraft/issues/new?template=leaderboard.yml)**

</div>

We review submissions from model teams and independent evaluators. For all **432 cases**, share [`composite.csv`](eval/USAGE.md#5-outputs) and either the five `per_video.csv` files or the generated videos.

## 🎨 Primer

**Primer** uses Qwen to locate objects described in the target prompt. It adds color and texture hints to the draft’s first frame, leaving the other 80 frames unchanged.

[Setup](Primer/README.md#setup) · [Annotate the excavator draft](Primer/README.md#annotate-a-draft)

## Citation

```bibtex
@article{hou2026worlddraft,
  title={WorldDraft: If Code Builds the World, Can Video Models Just Render It?},
  author={Hou, Zhiyu and Shu, Wen-Jie and Chen, Harold Haodong and Ruan, Weilin and Liao, Chenfei and Zhang, Liuzhou and Lan, Disen and Xu, Xiaogang and Chen, Qi and Lim, Ser-Nam},
  journal={arXiv preprint arXiv:2611.16217},
  year={2026}
}
```

## License

WorldDraft is released under the [Apache License 2.0](LICENSE).
