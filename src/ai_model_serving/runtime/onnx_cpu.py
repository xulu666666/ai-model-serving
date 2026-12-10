from typing import Any

from ai_model_serving.runtime.base import InferenceRuntime


class OnnxCpuRuntime(InferenceRuntime):
    """ONNX Runtime CPU adapter; imports onnxruntime lazily."""

    def __init__(self) -> None:
        self._session = None

    def load(self, model_path: str, options: dict[str, Any] | None = None) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("Install the optional dependency: pip install -e '.[onnx]'") from exc

        options = options or {}
        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = int(options.get("intra_op_num_threads", 4))
        session_options.inter_op_num_threads = int(options.get("inter_op_num_threads", 1))
        self._session = ort.InferenceSession(
            model_path,
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )

    def predict(self, inputs: dict[str, Any]) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError("Runtime has not loaded a model")
        outputs = self._session.run(None, inputs)
        names = [item.name for item in self._session.get_outputs()]
        return dict(zip(names, outputs, strict=True))

    def close(self) -> None:
        self._session = None
