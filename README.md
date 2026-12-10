# AI Model Serving

AI 模型部署与推理中心。负责模型制品接入、运行时适配、在线推理 API、服务生命周期管理和运行观测。

## 首期目标

- 以 ONNX Runtime CPU 为首个推理运行时。
- 通过统一 Runtime 接口隔离后续推理后端。
- 提供通用推理 API，以及车牌号、VIN 两个车辆视觉 OCR 场景 API。
- 支持模型版本、校验、加载、卸载与可观测性扩展。

## 车牌号与 VIN 场景

| 场景 | API | 推理步骤 |
|---|---|---|
| 车牌号 | `POST /v1/ocr/plate` | 车牌检测 → 透视矫正 → 字符识别 → 车牌规则校验 |
| VIN | `POST /v1/ocr/vin` | VIN 区域检测 → 图像增强 → 17 位识别 → 禁用字符/校验位校验 |

请求字段为 `image_base64`、可选 `request_id` 和 `options`。响应包含识别值、Top-K 候选、置信度、校验信息和模型版本。

**当前状态：** API 路由、场景配置、流水线协议和 VIN 校验工具已提交；实际检测/识别模型尚未注册。模型未就绪时接口明确返回 HTTP 503 / `MODEL_NOT_READY`，不会返回模拟识别结果。详细设计见 [车牌与 VIN 推理实现方案](docs/vehicle-ocr-implementation.md)。

## 架构边界

本仓库不负责数据标注、训练和模型微调（由 [ai-model-training](https://github.com/xulu666666/ai-model-training) 负责），也不负责面向业务方的能力目录、租户、计量和工作流编排（由 [ai-capability-platform](https://github.com/xulu666666/ai-capability-platform) 负责）。

## 技术选型

- Python 3.11+
- FastAPI + Pydantic
- ONNX Runtime CPU（可选依赖）
- pytest / Ruff / Docker

## 本地启动

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,onnx]"
uvicorn ai_model_serving.main:app --reload
```

## API

- `GET /health`
- `GET /ready`
- `POST /v1/inference`
- `POST /v1/ocr/plate`
- `POST /v1/ocr/vin`

## 安全约束

不得将真实业务图片、证件影像、个人信息、模型密钥或生产配置提交到 Git。不要记录图像 Base64 或原始图像内容到日志。
