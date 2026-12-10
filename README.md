# AI Model Serving

AI 模型部署与推理中心。首期车牌号与 VIN 复用既有 yqtx-text 两阶段 OCR，不创建车牌/VIN 专用识别模型。

## yqtx-text 两阶段识别

| 阶段 | 模型组合 | 调用方式 |
|---|---|---|
| 首读 | RapidOCR ONNX：PP-OCRv6 small det+rec，PP-OCRv4 mobile cls | use_det=True |
| 定向重读 | PP-OCRv4 mobile rec，读取 config-plate.yaml | use_det=False |

首读文本框经透视矫正后交给 rec-only 重读。车牌/VIN 规则层负责候选筛选、格式校验和人工复核提示。yqtx-seal 属于独立印章识别能力，不在本仓库这条车牌/VIN 文本流水线内。

## API

- POST /v1/ocr/plate
- POST /v1/ocr/vin
- GET /health
- GET /ready

请求 JSON：image_base64、可选 request_id、options。响应包括 value、confidence、Top-5 candidates、validation、model_versions。

## 安装与启动

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[vehicle-ocr,dev]"
uvicorn ai_model_serving.main:app --host 0.0.0.0 --port 8001
```

默认使用仓库 configs/rapidocr.yaml 和 configs/config-plate.yaml。若要复用你之前本机验证过的原配置（包含实际模型文件路径、字典和 rec_img_shape），设置：

```bash
export RAPIDOCR_PRIMARY_CONFIG=/absolute/path/to/your/rapidocr.yaml
export RAPIDOCR_REC_CONFIG=/absolute/path/to/your/config-plate.yaml
```

模型文件和字典应存放在受控目录，不提交 Git。当前仓库未包含你的本地模型权重或原始 config-plate.yaml；若未指定原配置，RapidOCR 会按配置使用其默认模型文件。

## 仓库边界

- ai-model-training：数据、标注、训练、评测和模型制品。
- 本仓库：RapidOCR ONNX 运行时适配、两阶段 OCR 编排和在线 API。
- ai-capability-platform：能力目录、门户、业务 API、租户治理和方案编排。

禁止将真实业务图片、证件影像、VIN/车牌个人数据或生产密钥提交 Git，也不要记录图像 Base64 到日志。
