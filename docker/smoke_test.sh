#!/bin/bash
# FunASR API smoke test
# 验证服务是否正常工作

BASE_URL="${1:-http://localhost:8000}"
SAMPLE_WAV="/tmp/funasr-sample.wav"

echo "=== FunASR API 测试 ==="
echo "服务地址: $BASE_URL"
echo ""

# 1. 健康检查
echo "1. 健康检查..."
HEALTH=$(curl -s "$BASE_URL/health")
echo "   $HEALTH"
echo ""

# 2. 下载测试音频
echo "2. 下载测试音频..."
curl -sL "https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/BAC009S0764W0121.wav" -o "$SAMPLE_WAV"
echo "   音频大小: $(du -h "$SAMPLE_WAV" | cut -f1)"
echo ""

# 3. 识别测试
echo "3. 识别测试..."
RESULT=$(curl -s "$BASE_URL/v1/audio/transcriptions" \
  -F "file=@$SAMPLE_WAV" \
  -F "model=sensevoice")
echo "   结果: $RESULT"
echo ""

# 4. 清理
rm -f "$SAMPLE_WAV"

echo "=== 测试完成 ==="
