# asr2srt — 音频转 SRT 字幕工具

通过 FunASR (Paraformer + VAD + 标点恢复) 将音频文件转为带时间轴的中文字幕。

## 依赖

- Docker 容器 `funasr-api:local`（GPU 加速）
- 音频文件格式：wav / mp3 / m4a

## 安装

```bash
git clone https://github.com/yinguobing/asr2srt.git
cd asr2srt
pip install requests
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

1. 调用 FunASR API 进行语音识别（Paraformer + VAD + 标点恢复）
2. 可选合并处理管线：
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
