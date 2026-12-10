# AI Model Serving

AI 模型部署与推理中心。负责模型制品接入、运行时适配、在线推理 API、服务生命周期管理和运行观测。

## 首期目标

- 以 ONNX Runtime CPU 为首个生产运行时。
- 通过统一 Runtime 接口隔离 ONNX Runtime、OpenVINO、Paddle Inference 等后续后端。
- 提供标准化健康检查与 OCR 推理 API；业务场景逻辑由模型/能力配置驱动，不写死在服务层。
- 支持模型版本、校验、加载、卸载与可观测性扩展。

## 架构边界

本仓库不负责数据标注、训练和模型微调（由 [ai-model-training](https://github.com/xulu666666/ocr-cpu-lab) 负责），也不负责面向业务方的能力目录、租户、计量和工作流编排（由 [ai-capability-platform](https://github.com/xulu666666/ai-capability-platform) 负责）。

## 技术选型（首期）

- Python 3.11+
- FastAPI + Pydantic
- ONNX Runtime CPU
- pytest
- Docker

## 本地启动

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
uvicorn ai_model_serving.main:app --reload
```

## API

- `GET /health`
- `GET /ready`
- `POST /v1/inference`（首期接口骨架，具体模型适配按契约实现）

## 目录

```
configs/                 运行时与服务配置
docs/                    架构、API、模型制品契约
src/ai_model_serving/
  api/                   HTTP 路由
  core/                  配置、日志、异常
  runtime/               推理运行时抽象与后端
  services/               模型加载与推理编排
tests/
```

## 安全约束

不得将真实业务图片、证件影像、个人信息、模型密钥或生产配置提交到 Git。通过环境变量或密钥管理系统注入敏感配置。
