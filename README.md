<div align="center">

<img src="assets/worlddraft-logo.png" width="480" alt="WorldDraft">

## If Code Builds the World, Can Video Models Just Render It?

Zhiyu Hou<sup>\*</sup>, Wen-Jie Shu<sup>\*</sup>, Harold H. Chen<sup>\*,†</sup>, Weilin Ruan, Chenfei Liao,<br>
Liuzhou Zhang, Disen Lan, Xiaogang Xu, Qi Chen, Ser-Nam Lim

SUSTech &nbsp; ZODA &nbsp; HKUST &nbsp; CUHK &nbsp; HKUST(GZ) &nbsp; FDU &nbsp; ZJU &nbsp; UCF

<sup>\*</sup> Equal Contribution &nbsp; <sup>†</sup> Project Lead

[Paper](https://arxiv.org/abs/2611.16217) &nbsp; | &nbsp; [Project Page](https://haroldchen19.github.io/WorldDraft-site/) &nbsp; | &nbsp; [Dataset](https://huggingface.co/datasets/KevinHuge/WorldDraft) &nbsp; | &nbsp; [BibTeX](#citation) &nbsp; | &nbsp; [License](LICENSE)

</div>

<p align="center"><img src="assets/performance.webp" width="100%" alt="Performance of leading video models on WorldDraft across Rendering Performance, Granularity Gains, and Conflict Robustness."></p>

## 📌 News

- **12/24/2026:** [PixRenderer](https://arxiv.org/abs/2612.41443) (5B) reports **60.38** overall on WorldDraft.
- **12/08/2026:** 🎉 [LynnReal-Omni 2.0](https://arxiv.org/html/2612.11071v1#S6.T4) tops the [WorldDraft leaderboard](https://haroldchen19.github.io/WorldDraft-site/#leaderboard) with an official **66.81** overall. Congrats!
- **11/13/2026:** Paper released.
- **11/11/2026:** Benchmark data and evaluation code released.

## 🌟 Overview

**WorldDraft benchmarks video models as generative renderers:** executable 4D world → draft video → photorealistic video. It tests whether models preserve the draft's geometry, motion, events, and camera while realizing the target appearance specified in text.

<p align="center"><img src="assets/overview.webp" width="100%" alt="WorldDraft overview: six dynamic challenge categories and a 3 × 3 grid of draft granularity and appearance alignment, yielding 432 paired cases across 48 worlds."></p>

- **48 worlds, six challenges:** multi-entity orchestration (A), multi-stage dynamics (B), occlusion and reappearance (C), camera motion (D), non-rigid deformation (E), and hybrid interactions (F).
- **432 paired cases:** a 3 × 3 design crosses draft granularity (abstract, simulation, previs) with appearance alignment (neutral, aligned, conflicting), holding dynamics and the target prompt fixed.
- **12 video models:** world preservation and visual realization are evaluated through Rendering Performance, Granularity Gains, and Conflict Robustness.

See the [project page](https://haroldchen19.github.io/WorldDraft-site/) for the leaderboard and video comparisons.

## 📊 Benchmark

| Metric group | Metrics |
|---|---|
| Entity & spatial | Global / Local Count, BBox IoU |
| Motion & event | Matched Track Coverage, Interaction Success Rate (ISR), Event Timing Coverage |
| Camera | Rotation error, translation error, CamMC (D series) |
| Render fidelity | Attribute QA (RF), image quality, aesthetic quality, CLIP alignment |
| Appearance persistence | Target attribute persistence (AP) |
| Disentanglement | Source color leakage under conflicting appearance (SL) |

Ground truth is exported from Blender: visible-instance masks, entity boxes, event boundaries, and camera trajectories. See the [metric protocol](eval/docs/metrics.md) for definitions, sampling, and aggregation. The paper's composite scores (WP, RF, VQ, AP, and Overall) are computed from these metrics by `worlddraft_eval/report/composite.py` ([§10](eval/docs/metrics.md#10-aggregation)) and written alongside the per-family tables in the report directory.

## 🚀 Getting started

```bash
git clone https://github.com/KevinHuge/WorldDraft.git
cd WorldDraft
bash eval/download_data.sh                # add --with-scenes to include the Blender scenes
```

Set up the evaluation environments and model weights as described in the [evaluation guide](eval/USAGE.md#1-environments), then:

1. Generate videos from `data/drafts/<case>/<case>_<cell>/<case>_<cell>.mp4` with `data/drafts/<case>/target_prompt.txt`. Save each result as `<videos>/<model>/<case>/<cell>/output.mp4`.
2. Register how your model receives the draft in [`eval/configs/models.yaml`](eval/configs/models.yaml).
3. Run all evaluation stages and build the report:

   ```bash
   bash eval/eval.sh --videos <videos> --models <model> --out eval/results/<model>
   ```

Per-stage commands and output formats are documented in [eval/USAGE.md](eval/USAGE.md).

## 📁 Repository

| Path | Contents |
|---|---|
| [eval/](eval/README.md) | Evaluation package, protocols, configs, and requirements |
| [data/](data/README.md) | Benchmark data downloaded from Hugging Face; large files are not tracked |

Documents: [Evaluation guide](eval/USAGE.md) (environment setup and commands) · [Metric protocol](eval/docs/metrics.md) · [Data guide](eval/docs/data.md) (file formats and ground-truth generation).

## 📝 Citation

If you find WorldDraft useful, please cite:

```bibtex
@article{hou2026worlddraft,
  title={WorldDraft: If Code Builds the World, Can Video Models Just Render It?},
  author={Hou, Zhiyu and Shu, Wen-Jie and Chen, Harold Haodong and Ruan, Weilin and Liao, Chenfei and Zhang, Liuzhou and Lan, Disen and Xu, Xiaogang and Chen, Qi and Lim, Ser-Nam},
  journal={arXiv preprint arXiv:2611.16217},
  year={2026}
}
```

## 📄 License

WorldDraft is released under the [Apache License 2.0](LICENSE).
