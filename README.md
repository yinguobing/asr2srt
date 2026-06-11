# asr2srt — 音频转 SRT 字幕工具

通过 FunASR (Paraformer + VAD + 标点恢复) 将音频文件转为带时间轴的中文字幕。

## 依赖

- Docker（GPU 加速，需 CUDA + nvidia-docker）
- 音频文件格式：wav / mp3 / m4a

## 快速开始

### 1. 构建 FunASR API 容器

```bash
cd docker
docker compose build
docker compose up -d
```

首次启动会自动下载模型（～2GB），等待约 1-2 分钟后健康检查通过即可使用。

### 2. 安装脚本依赖

```bash
pip install requests
```

### 3. 生成字幕

```bash
python3 asr2srt.py speech.wav -o speech.srt
```

## 用法

```bash
# 原始断句输出
python3 asr2srt.py speech.wav -o speech.srt

# 合并模式（短句合并 + 长句分割 + 过渡词修正）
python3 asr2srt.py speech.wav -o speech.srt --merge

# 自定义参数
python3 asr2srt.py speech.wav -o speech.srt --merge --min-chars 15 --min-dur 2000 --max-chars 25

# 显示详细信息
python3 asr2srt.py speech.wav -o speech.srt --merge --verbose
```

## 工作流程

1. 构建并启动 Docker 容器，运行修改版 FunASR API Server（已修复时间戳输出）
2. 调用 FunASR API 进行语音识别（Paraformer + VAD + 标点恢复）
3. 可选合并处理管线：
   - **长句二次分割**：按关键词分割过长句子
   - **智能合并**：短句按长度/时长合并，终止标点处硬分割
   - **过渡词修正**：将句尾过渡词移至下一句开头

## 输出格式

标准 SRT (SubRip) 格式：

```
1
00:00:01,200 --> 00:00:04,500 
大家好，今天我们来聊聊AI

2
00:00:04,800 --> 00:00:08,200 
首先，ASR技术已经非常成熟了
```

## License

MIT
