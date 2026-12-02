# Matrix-Game 动作控制与场景回访实验

从一张街景图出发，同样的随机种子分别向左看和向右看，两段视频会怎样分叉？先左转再右转，原先看到的地标能否再次出现？

本仓库提供 Matrix-Game 2.0 universal 的实验入口与[开发计划](PLAN.md)。已在 CPU 检查四种动作序列的长度、符号和张量形状。GPU 视频、延迟和回访评分待实测。推理复用上游生成器、去噪器和缓存。这里实现固定动作输入、实验记录和视频解码核对。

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

`actions.json` 记录首帧 SHA-256、种子、版本和逐帧水平动作。上游输出原始视频 `demo.mp4` 与叠加动作图标的 `demo_icon.mp4`。两个视频均能解码到预期帧数后写入 `result.json`，包括帧数、显卡、PyTorch 峰值分配显存，以及从加载模型到导出视频的耗时。每次运行使用新目录；中断的试次可以保留作排错。用原始视频盲评，再看动作图标复盘。播放器显示的 12 FPS 是上游导出帧率，模型生成吞吐需要单独计时。

## 源码阅读顺序

1. 从本仓库的 `camera_yaw` 和 `action_tensors` 看逐帧动作是如何变成鼠标及键盘条件的。
2. [离线生成入口](https://github.com/SkyworkAI/Matrix-Game/blob/51913b2bfa78a6d54de912b8348b1d318f4d36e2/Matrix-Game-2/inference.py)负责裁剪、VAE 编码、首帧掩码、随机噪声和条件组装。
3. [因果生成流水线](https://github.com/SkyworkAI/Matrix-Game/blob/51913b2bfa78a6d54de912b8348b1d318f4d36e2/Matrix-Game-2/pipeline/causal_inference.py)负责按块去噪，使用干净上下文更新视觉、键盘和鼠标缓存，并调用视频解码器。
4. 实时输入另有官方流式入口。本仓库的可重复动作走离线入口。模型权重、示例图片和上游代码分别从原项目获取。
