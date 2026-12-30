<h1 align="center">RANGER: Learning Socially Aware Visual Navigation Skills via Guided Exploration and Refinement</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2611.41562"><img alt="Paper on arXiv" src="https://img.shields.io/badge/Paper-arXiv-B31B1B?style=flat&amp;logo=arxiv"></a>
  <a href="https://yhpang02.github.io/ranger/"><img alt="RANGER project page" src="https://img.shields.io/badge/Project-Page-247A86?style=flat&amp;logo=githubpages"></a>
  <a href="https://huggingface.co/yhpang02/ranger"><img alt="RANGER model on Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-Model-FFCC4D?style=flat&amp;logo=huggingface"></a>
</p>

This repository provides a standalone deployment of RANGER for
pedestrian-aware obstacle avoidance. Given onboard RGB-D observations
and a local goal, RANGER plans a short-horizon trajectory that guides
the robot toward the goal while avoiding pedestrians and obstacles.

## Install

Tested with Python 3.10 and PyTorch 2.2.2 (cu121).
The commands below reproduce the tested GPU environment.

```bash
python -m pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install numpy==1.26.0 scipy==1.15.3 opencv-python==4.9.0.80 \
  Flask==3.1.1 Pillow==11.2.1 PyYAML==6.0.3 diffusers==0.33.1
```

## Deploy

Download [ranger.pt from Hugging Face](https://huggingface.co/yhpang02/ranger/resolve/main/ranger.pt).
From the repository root, verify the checkpoint and start the server:

```bash
curl -fL https://huggingface.co/yhpang02/ranger/resolve/main/ranger.pt -o ranger.pt
python serve.py --checkpoint ranger.pt --check
python serve.py --checkpoint ranger.pt --device cuda:0
```

In another terminal, check readiness:

```bash
curl -fsS http://127.0.0.1:9052/health
```

The server binds to localhost. Call `/navigator_reset` with camera
intrinsics and batch size, then send RGB, depth PNG (units of 0.0001 m),
and a local point goal to `/pointgoal_step`.

## Citation

If you use RANGER in your research, please cite our [arXiv paper](https://arxiv.org/abs/2611.41562):

```bibtex
@misc{pang2026ranger,
  title         = {{RANGER}: Learning Socially Aware Visual Navigation Skills via Guided Exploration and Refinement},
  author        = {Pang, Yuhan and Xia, Bingyi and Chen, Yizhong and Chen, Zhewei and Bao, Han and Liu, Fang and Xu, Wenjun and Wang, Jiankun},
  year          = {2026},
  eprint        = {2611.41562},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2611.41562}
}
```

## Acknowledgements

We thank the authors of [NavDP](https://github.com/InternRobotics/NavDP),
[FLUX](https://github.com/Zeying-Gong/FLUX), and
[Flow-GRPO](https://github.com/yifan123/flow_grpo) for releasing their work.
