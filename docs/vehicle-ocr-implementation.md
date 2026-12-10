# 车牌号与 VIN 推理实现（复用既有 yqtx-text）

## 核心结论

车牌与 VIN 不拥有独立的专用识别模型。两者统一调用 yqtx-text；模型负责给出独立读数，准确率主要由候选几何关系、字符规则、VIN 校验位、车牌语法和必要的定向重读共同保障。yqtx-seal 是独立印章识别模型，不进入这条文本 OCR 链路。

## 两阶段模型配置

| 环节 | 对外模型 | 内部权重/配置 | 用途 |
|---|---|---|---|
| 首读 | yqtx-text | RapidOCR ONNX：PP-OCRv6 small det+rec，PP-OCRv4 mobile cls | 全场景首读，车牌整图、VIN 行文本 |
| 单行 rec-only | yqtx-text，use_det=False | config-plate.yaml：PP-OCRv4 mobile rec | 车牌矫正块、VIN 定向重读、姓名扩框重读 |

官方 RapidOCR 3.9+ 文档说明默认模型组合为 PP-OCRv6 small det/rec + PP-OCRv4 mobile cls，并支持通过 use_det=False 进入分类/识别或纯识别路径。当前仓库显式配置这两个阶段，避免默认值随依赖升级漂移。

## 当前 Serving 实现

1. RapidOCR 首读实例执行 use_det=True、use_cls=True、use_rec=True。
2. 读取首读文本行四点框，对文本行做透视矫正。
3. 将矫正 crop 交给独立 RapidOCR rec-only 实例，调用 use_det=False、use_cls=True、use_rec=True。
4. 合并首读与重读结果，去重并返回 Top-5 候选。
5. 车牌规则和 VIN 长度/禁用字符/校验位仅用于候选筛选与复核提示，不修改模型读数。

## 配置

- 首读配置：configs/rapidocr.yaml
- rec-only 配置模板：configs/config-plate.yaml
- RAPIDOCR_PRIMARY_CONFIG：指定之前已验证的首读配置。
- RAPIDOCR_REC_CONFIG：指定之前真实使用的 config-plate.yaml。优先使用原文件，以保留模型路径、字典、rec_img_shape 等全部参数。
- 安装：pip install -e ".[vehicle-ocr,dev]"

当前 Git 仓库没有用户本机原始权重、字典和原始 config-plate.yaml。仓库中的 config-plate.yaml 只是可运行模板，不声称与用户本地配置逐字段一致。

## API

- POST /v1/ocr/plate
- POST /v1/ocr/vin

请求字段 image_base64、request_id、options；响应包含识别值、置信度、候选读数、校验信息和模型版本。

## 与既有流程的差异边界

当前接入已实现“首读文本框 -> 透视矫正 -> rec-only 重读”的通用链路。原系统若还有车牌专属 ROI 定位、倾斜块裁剪、VIN 位置先验或按车辆型号/区域配置的语法纠错，应从原项目迁移其具体函数和配置，而不能把文本行检测框等同于完整车牌定位框。

## 安全与质量

VIN 禁用字符 I/O/Q 会保留在候选读数中并标记为非法，不会被静默删除，以免改变模型原始读数。校验位只在目标市场适用时作为辅助质量信号。不得记录原图、Base64、真实 VIN 或车牌。
