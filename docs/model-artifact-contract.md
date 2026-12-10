# 模型制品契约（Serving 侧）

模型目录采用不可变版本目录：

```
artifacts/models/<model_name>/<version>/
  model.onnx
  manifest.json
  labels.json              # 可选
  preprocess.json          # 可选
  postprocess.json         # 可选
  evaluation.json          # 可选
```

manifest 至少包含：

- model_name：稳定模型标识
- version：语义化或数据集/训练版本标识
- task：任务类型，如 text_recognition、text_detection、document_extraction
- format：onnx
- runtime：兼容运行时及版本约束
- input/output：张量名称、形状、数据类型
- preprocessing/postprocessing：配置引用
- sha256：制品校验值
- metrics：离线评测摘要

禁止在制品包中包含训练集原图、标注中的个人信息、访问令牌或生产密钥。
