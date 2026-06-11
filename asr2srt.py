#!/usr/bin/env python3
"""ASR → SRT 字幕生成工具

通过 FunASR (Paraformer + VAD + 标点恢复) 将音频文件转为带时间轴的 SRT 字幕。

依赖: Docker 容器 funasr-api:local，GPU 加速，FunASR 模型预加载。

用法:
    python3 asr2srt.py input.wav -o output.srt
    python3 asr2srt.py input.wav -o output.srt --min-chars 15 --min-dur 2000
    python3 asr2srt.py input.wav -o output.srt --no-merge-by-punct
"""

import argparse
import json
import os
import re
import requests
import sys

# ── 默认配置 ──────────────────────────────────────────────────────────
DEFAULT_MIN_CHARS = 10          # 少于这个字符数 → 合并
DEFAULT_MIN_DUR_MS = 1500       # 少于这个时长(ms) → 合并


# ── 工具函数 ──────────────────────────────────────────────────────────

def ms2srt(ms: int) -> str:
    """毫秒 → SRT 时间格式 HH:MM:SS,mmm"""
    ms = int(ms)
    h = ms // 3600000
    m = (ms % 3600000) // 60000
    s = (ms % 60000) // 1000
    ms = ms % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


PUNCT_TERMINAL = re.compile(r'[。！？.!?…]$')


# 句首过渡词：被 VAD 单独切出，不应吞入前一句尾部
TRANSITION_WORDS = sorted(
    ["首先", "其次", "然后", "最后",
     "第一", "第二", "第三", "第四", "第五",
     "一是", "二是", "三是"],
    key=len, reverse=True
)


def has_terminal_punct(text: str) -> bool:
    """是否以终止标点结尾（句号/问号/感叹号/省略号）
    在 clean_text 之前判断，保留原始标点。
    """
    return bool(PUNCT_TERMINAL.search(text.strip()))


def clean_text(text) -> str:
    """清理 ASR 输出的文本"""
    if isinstance(text, list):
        text = ''.join(text)
    # 去掉 SenseVoice 情感标签 <|HAPPY|> 等
    text = re.sub(r'<\|[^|]*\|\s*>', '', text)
    # 去掉句子开头/结尾的杂质
    text = text.strip().rstrip('、，。').strip()
    return text


# ── 通过 FunASR API 执行 ASR ────────────────────────────────────────

FUNASR_API_URL = "http://localhost:8000/v1/audio/transcriptions"


def run_asr_via_api(audio_path: str) -> list | None:
    """调用 FunASR HTTP API 获得带时间戳的句子列表

    Returns:
        [{"text": str, "timestamp": [[start_ms, end_ms]]}, ...]
    """
    import requests

    with open(audio_path, "rb") as f:
        resp = requests.post(
            FUNASR_API_URL,
            files={"file": (os.path.basename(audio_path), f, "audio/wav")},
            data={
                "model": "paraformer",
                "response_format": "verbose_json",
            },
            timeout=300,
        )
    resp.raise_for_status()
    result = resp.json()

    segments = result.get("segments", [])
    if not segments:
        return None

    info = []
    for seg in segments:
        start_ms = int(seg["start"] * 1000)
        end_ms = int(seg["end"] * 1000)
        info.append({
            "text": seg["text"],
            "timestamp": [[start_ms, end_ms]],
        })
    return info


# ── 长句二次分割 ────────────────────────────────────────────────────

# 语义分割关键词：在这些词之前断开
SPLIT_KEYWORDS = [
    "原始文档", "不方便",
    "但是", "但", "然而", "不过",
    "因此", "所以",
    "例如", "比如", "譬如",
    "另外", "此外", "同时",
    "首先", "其次", "然后", "最后",
    "另外一方面", "另一方面",
]

# 字符索引 → timestamp 索引的匹配（跳过 punc 模型添加的标点/空格）
def _text_pos_to_ts_index(text: str, char_pos: int) -> int:
    """文本中的字符位置 → timestamp 索引

    FunASR 返回的 text 经 punc 模型插入了标点，
    但 timestamp 只对应原始语音内容（不含 punc 插入的标点）。
    用 r"\\w" 匹配所有 Unicode 字词字符（含中文），跳过标点和空格。
    """
    prefix = text[:char_pos]
    return len(re.findall(r'\w', prefix))


def split_long_sentences(info: list, max_chars: int = 30) -> list:
    """对过长的句子按关键词做二次分割

    只分割无内部终止标点的长句。分割不跨 timestamp 边界。
    返回新的 info 列表（不含 timestamp 的纯文本用于合并）。
    """
    result = []

    for s in info:
        raw_text = s["text"]
        ts = s["timestamp"]
        if isinstance(raw_text, list):
            raw_text = ''.join(raw_text)
        if not ts:
            result.append(s)
            continue

        # 不够长 → 不分割
        if len(raw_text) <= max_chars:
            result.append(s)
            continue

        # 找最早出现的分割关键词（在前 30%-70% 区域内）
        best_pos = -1
        best_kw = ""
        mid_start = int(len(raw_text) * 0.1)
        mid_end = int(len(raw_text) * 0.8)

        for kw in SPLIT_KEYWORDS:
            pos = raw_text.find(kw)
            if pos != -1 and mid_start <= pos <= mid_end:
                if best_pos == -1 or pos < best_pos:
                    best_pos = pos
                    best_kw = kw

        if best_pos == -1:
            result.append(s)
            continue

        # 分割
        pos = best_pos
        ts_idx = _text_pos_to_ts_index(raw_text, pos)

        if ts_idx <= 0 or ts_idx >= len(ts):
            result.append(s)
            continue

        # 前半段
        ts1 = ts[:ts_idx]
        text1 = raw_text[:pos].rstrip('，、，。！？；：')
        if isinstance(text1, list):
            text1 = ''.join(text1)

        # 后半段
        ts2 = ts[ts_idx:]
        text2 = raw_text[pos:].lstrip('，、，。！？；：')
        if isinstance(text2, list):
            text2 = ''.join(text2)

        if ts1 and text1.strip():
            result.append({"text": text1, "timestamp": ts1})
        if ts2 and text2.strip():
            result.append({"text": text2, "timestamp": ts2})

    return result


# ── 合并逻辑 ──────────────────────────────────────────────────────────

Sentence = dict  # {"text": str, "start": int, "end": int}


def merge_sentences(info: list, min_chars: int, min_dur_ms: int,
                    protect_punct: bool) -> list:
    """将 FunASR 返回的 sentence_info 合并为合理段落

    策略（D方案）:
    1. 以终止标点结尾 → 硬边界，独立成条
    2. 未达 min_chars 或 min_dur_ms → 合并到前一句
    3. 其余 → 独立成条

    ⚠️ 标点检查在 clean_text 之前，避免标点被清理后漏判。
    """
    merged: list[Sentence] = []

    for s in info:
        ts = s["timestamp"]
        if not ts:
            continue

        st = ts[0][0]
        et = ts[-1][1]

        # 先检查原始文本是否有终止标点（在清理之前）
        raw_text = s["text"]
        if isinstance(raw_text, list):
            raw_text = ''.join(raw_text)
        is_complete = has_terminal_punct(raw_text) if protect_punct else False

        # 再清理
        text = clean_text(raw_text)
        if not text:
            continue

        if is_complete:
            # 硬边界：独立成条
            merged.append({"text": text, "start": st, "end": et})
            continue

        if merged and (len(text) < min_chars or et - st < min_dur_ms):
            # 太短/太快 → 合并到前一句
            merged[-1]["text"] += text
            merged[-1]["end"] = et
        else:
            merged.append({"text": text, "start": st, "end": et})

    return merged


def fix_merged_transition_words(sentences: list[Sentence]) -> list[Sentence]:
    """后处理：把被吞到句尾的过渡词移到下一句开头

    例如 "...大相径庭首先" + "视频播客多采用..."
    → "...大相径庭" + "首先视频播客多采用..."
    """
    if len(sentences) < 2:
        return sentences

    result: list[Sentence] = []
    pending: str | None = None
    pending_start: int | None = None

    for s in sentences:
        text = s["text"]
        start = s["start"]

        # 检查句尾是否有过渡词
        matched = None
        for tw in TRANSITION_WORDS:
            if text.endswith(tw):
                matched = tw
                break

        if matched and len(text) > len(matched):
            # 有过渡词在句尾 → 前半段入列，过渡词暂存
            prefix = text[:-len(matched)]
            result.append({"text": prefix, "start": start, "end": s["end"]})
            pending = matched
            pending_start = start
        else:
            # 普通句子：如果有 pending 过渡词，拼到开头
            # ⚠️ 不修改 s["start"]，过渡词的具体时间戳已丢失，
            # 修改会导致时间戳重叠。保留下一句的 start 更安全。
            if pending is not None:
                s["text"] = pending + s["text"]
                pending = None
                pending_start = None
            result.append(s)

    # 如果最后还有 pending（最后一句以过渡词结尾），拼回最后一条
    if pending is not None and result:
        result[-1]["text"] += pending

    return result


def sentences_to_srt(sentences: list[Sentence]) -> str:
    """Sentence 列表 → SRT 格式字符串"""
    lines = []
    for i, s in enumerate(sentences, 1):
        lines.append(f"{i}")
        lines.append(f"{ms2srt(s['start'])} --> {ms2srt(s['end'])} ")
        lines.append(f"{s['text']}\n")
    return "\n".join(lines)


# ── CLI ───────────────────────────────────────────────────────────────

def parse_args(argv: list | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ASR → SRT: 音频转带时间轴中文字幕",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s speech.wav -o speech.srt                  (原始全量: ASR原始断句)
  %(prog)s speech.wav -o speech.srt --merge          (合并模式: 短句合并+分割+修正)
  %(prog)s speech.wav -o speech.srt --merge --max-chars 25  (合并+长句分割)
        """,
    )
    parser.add_argument("audio", help="输入音频文件路径（wav / mp3 / m4a）")
    parser.add_argument("-o", "--output", default="output.srt",
                        help="输出 SRT 文件路径（默认: output.srt）")
    parser.add_argument("--min-chars", type=int, default=DEFAULT_MIN_CHARS,
                        help=f"句子最短字符数（默认: {DEFAULT_MIN_CHARS}）")
    parser.add_argument("--min-dur", type=int, default=DEFAULT_MIN_DUR_MS,
                        help=f"句子最短时长(ms)，低于此值合并（默认: {DEFAULT_MIN_DUR_MS}）")
    parser.add_argument("--merge", action="store_true",
                        help="开启合并模式：短句合并 + 长句分割 + 过渡词修正")
    parser.add_argument("--no-punct-protect", action="store_true",
                        help="关闭标点保护（仅在 --merge 模式下生效）")
    parser.add_argument("--max-chars", type=int, default=0,
                        help="长句二次分割阈值(字符)，0=关闭，仅在 --merge 模式下生效（默认: 0）")
    parser.add_argument("--verbose", action="store_true", help="显示详细信息")

    return parser.parse_args(argv)


def main(argv: list | None = None) -> int:
    args = parse_args(argv)

    if not os.path.isfile(args.audio):
        print(f"❌ 文件不存在: {args.audio}", file=sys.stderr)
        return 1

    if args.verbose:
        print(f"📂 输入: {args.audio}")
        print(f"📄 输出: {args.output}")

        mode = "合并" if args.merge else "原始全量"
        extra = ""
        if args.merge:
            extra = f", min_chars={args.min_chars}, min_dur={args.min_dur}ms, "
            extra += f"punct_protect={not args.no_punct_protect}, "
            extra += f"max_chars={args.max_chars if args.max_chars > 0 else 'off'}"
        print(f"📏 模式: {mode}{extra}")

    # 1. ASR
    if args.verbose:
        print("🎤 ASR 识别中...")
    try:
        info = run_asr_via_api(args.audio)
    except requests.exceptions.RequestException as e:
        print(f"❌ ASR API 请求失败: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"❌ ASR 执行失败: {e}", file=sys.stderr)
        return 1

    if not info:
        print("❌ ASR 未识别到语音", file=sys.stderr)
        return 1

    if args.verbose:
        print(f"📝 ASR 识别出 {len(info)} 条原始语句")

    # ── 默认：原始全量输出（不合并、不分割、不修正）──
    if not args.merge:
        sentences = []
        for s in info:
            ts = s["timestamp"]
            if not ts:
                continue
            raw_text = s["text"]
            if isinstance(raw_text, list):
                raw_text = ''.join(raw_text)
            text = clean_text(raw_text)
            if text:
                sentences.append({
                    "text": text,
                    "start": ts[0][0],
                    "end": ts[-1][1],
                })
        if args.verbose:
            print(f"📄 原始全量: {len(sentences)} 条")

    # ── 合并模式 ──
    else:
        # 长句二次分割（可选）
        if args.max_chars > 0:
            before = len(info)
            info = split_long_sentences(info, max_chars=args.max_chars)
            if args.verbose:
                print(f"✂️ 长句分割: {before} → {len(info)} 条")

        # 合并
        sentences = merge_sentences(
            info, args.min_chars, args.min_dur, not args.no_punct_protect
        )
        if args.verbose:
            print(f"🔗 合并后 {len(sentences)} 条字幕")

        # 修正句尾过渡词
        before = len(sentences)
        sentences = fix_merged_transition_words(sentences)
        if args.verbose and len(sentences) != before:
            print(f"🔀 过渡词修正: {before} → {len(sentences)} 条")

    # 输出
    srt_content = sentences_to_srt(sentences)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(srt_content)

    if args.verbose:
        print(f"✅ 已写入 {args.output}")
        preview_lines = srt_content.strip().split("\n")[:7]
        print(f"\n--- 预览 ---")
        print("\n".join(preview_lines))

    return 0


if __name__ == "__main__":
    sys.exit(main())
