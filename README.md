# Matrix-Game 动作控制与场景回访实验

从一张街景图出发，同样的随机种子分别向左看和向右看，两段视频会怎样分叉？先左转再右转，原先看到的地标能否再次出现？

本仓库使用 Matrix-Game 2.0 universal 预训练权重研究相机动作和场景回访。入口包括键盘分块交互、固定动作回放、等容量视觉缓存策略和独立动作评测。第一次读代码可以直接打开[半小时讲解](快速上手.md)；原始范围和资源估算见[开发计划](PLAN.md)。

[实测结果与失败案例](RESULTS.md) · [四路视频](results/media/residential.mp4) · [逐试次记录](results/trials.json)

## 在 VS Code 看第一组输入

在本仓库根目录运行，无需模型权重。

```bash
python3 experiment.py preview --action return
```

打开 `experiment.py` 中的 `camera_yaw`。默认 15 个 latent 帧对应 57 个动作时间点。首帧动作是零，随后 28 帧给水平鼠标分量 −0.1，再用 28 帧给 +0.1。两个方向的输入互相抵消，实际相机是否返回要看生成画面。键盘四维全零，以便单独观察转视角。模型输入裁剪到 640×352。

## 在 Linux GPU 运行第一组配对实验

上游列出 Linux、至少 24 GB 显存和 64 GB 主存，测试平台为 A100/H100。先用 Python 3.10 环境按[上游安装说明](https://github.com/SkyworkAI/Matrix-Game/blob/51913b2bfa78a6d54de912b8348b1d318f4d36e2/Matrix-Game-2/README.md)配置匹配驱动的 PyTorch、FlashAttention、Apex 和其余依赖。下列命令均从本实验仓库根目录执行。首次获取上游源码：

```bash
git clone https://github.com/SkyworkAI/Matrix-Game.git upstream
git -C upstream checkout 51913b2bfa78a6d54de912b8348b1d318f4d36e2
```

在已激活的 GPU 环境中，安装上游工程：

```bash
(cd upstream/Matrix-Game-2 && python -m pip install -r requirements.txt && python setup.py develop)
```

使用 Hugging Face 的 `hf` 命令下载 universal 推理所需文件，约 11.8 GB。慢速连接优先复用同一权重目录。上游 requirements 的依赖版本范围较宽，首次跑通后记录 `pip freeze`。

```bash
hf download Skywork/Matrix-Game-2.0 --revision 08c42d1a99e57e79df60a964bb815618cdf460f8 --include 'base_distilled_model/*' 'Wan2.1_VAE.pth' 'models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth' 'xlm-roberta-large/*' --local-dir weights
```

先选择一张可用 GPU，再逐条运行。可将同一条 `--image` 替换为自己的道路首帧。为便于配对，用原始图查看中心裁剪后仍保留哪些静态地标。

```bash
python experiment.py run --upstream upstream/Matrix-Game-2 --weights weights --image upstream/Matrix-Game-2/demo_images/universal/0000.png --action left --seed 42 --output runs/left-42
python experiment.py run --upstream upstream/Matrix-Game-2 --weights weights --image upstream/Matrix-Game-2/demo_images/universal/0000.png --action right --seed 42 --output runs/right-42
```

`actions.json` 记录首帧 SHA-256、种子、版本和逐帧水平动作。上游输出原始视频 `demo.mp4` 与叠加动作图标的 `demo_icon.mp4`。两个视频均能解码到预期帧数后写入 `result.json`，包括帧数、显卡、PyTorch 峰值分配显存，以及独立的加载时间、生成与文件导出时间、首块和完整去噪解码时间。每次运行使用新目录；中断的试次可以保留作排错。用原始视频盲评，再看动作图标复盘。播放器显示的 12 FPS 是上游导出帧率，本实验用 CUDA 事件测量模型生成吞吐。

## 源码阅读顺序

1. 从本仓库的 `camera_yaw` 和 `action_tensors` 看逐帧动作是如何变成鼠标及键盘条件的。
2. [离线生成入口](https://github.com/SkyworkAI/Matrix-Game/blob/51913b2bfa78a6d54de912b8348b1d318f4d36e2/Matrix-Game-2/inference.py)负责裁剪、VAE 编码、首帧掩码、随机噪声和条件组装。
3. [因果生成流水线](https://github.com/SkyworkAI/Matrix-Game/blob/51913b2bfa78a6d54de912b8348b1d318f4d36e2/Matrix-Game-2/pipeline/causal_inference.py)负责按块去噪，使用干净上下文更新视觉、键盘和鼠标缓存，并调用视频解码器。
4. 实时输入另有官方流式入口。可重复动作走离线入口，逐块交互走 interact.py。模型权重、示例图片和上游代码分别从原项目获取。

## 在 VS Code 选择下一步动作

在终端选择动作，每次输入生成一个新的视频块。左、右代表转视角，strafe-left 与 strafe-right 代表侧移。终端会显示本块 MP4 的文件名；全部动作结束后还会导出完整回放。第一块 9 帧，随后每块 12 帧。首帧预处理及加载模型需要时间，输入到分块文件写好的时间记入 interactions.json。

```bash
python interact.py --upstream upstream/Matrix-Game-2 --weights weights --image inputs/road393.png --output runs/interactive-demo --blocks 5
```

要用同一序列复查交互入口，可传入 `--replay still left left right right`。inputs 路径由用户提供。

## 批量重放与拟合选择器

下例使用独立的输出目录；将图像换成实际输入。suite 在同一进程加载一次模型，对每个试次重置相同随机种子。先跑静止、左右转和回转四条近期缓存基线，再跑固定锚点和动作策略的回转。每组控制视觉 KV 容量为 6 个 latent 时间步，键鼠缓存保持模型原配置。

```bash
python experiment.py suite --upstream upstream/Matrix-Game-2 --weights weights --image inputs/road393.png --seed 42 --output runs/road393-42
python evaluate.py runs results.csv
```

训练阶段需至少两张不同的首帧。用训练首帧的基线 rollout 构造候选记忆的成对排序标签，指定另一张首帧的 SHA-256 作留出，训练命令和推理命令如下。训练为独立两参数逻辑回归，主干生成器权重冻结。只给评估器使用已经生成的视频画面。

```bash
python fit_selector.py runs selector.json --holdout-sha 417d3e65c300f655d9bf1ea73c88c56fff5fcf605cd01483e88c70634f195bd2
python experiment.py run --upstream upstream/Matrix-Game-2 --weights weights --image inputs/road393.png --seed 42 --action return --policy learned --selector selector.json --output runs/heldout-learned-42
```

在 A6000 上使用 Python 3.10、torch 2.5.1+cu124、torchvision 0.20.1+cu124、FlashAttention 2.7.4.post1、diffusers 0.35.2、transformers 4.57.1、OmegaConf 2.3.0、PyAV 17.1.0、OpenCV 4.10.0。实验设置 `TORCH_COMPILE_DISABLE=1` 以使用 eager 执行，避免基准包含首次编译。设置 `CUDA_VISIBLE_DEVICES` 选择可用 GPU。

## 来源

生成基座来自 [SkyworkAI / Matrix-Game](https://github.com/SkyworkAI/Matrix-Game) 及[模型权重](https://huggingface.co/Skywork/Matrix-Game-2.0)。道路首帧来自 KITTI（A. Geiger、P. Lenz、C. Stiller、R. Urtasun）；视频和关键帧由道路首帧裁剪、生成与排版而来，按 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) 分享。[KITTI 数据说明](https://www.cvlibs.net/datasets/kitti/)

仓库附三张用于重放的 KITTI 首帧。residential.png 对应 raw drive 2011_09_26_drive_0020_sync 的 image_02 帧 0000000000；road351.png 和 road393.png 对应 KITTI object 的 image_2/000351.png 和 000393.png。输入沿用上述 KITTI 署名及许可证。训练选择器使用前两张首帧的基线轨迹，第三张专用于留出评价。

GPU 环境就绪后，可以在仓库根目录用一条命令打开交互。默认连续输入 5 次，每次可以选择 left、right、still、forward、back、strafe-left 或 strafe-right。

```bash
bash play.sh
```
