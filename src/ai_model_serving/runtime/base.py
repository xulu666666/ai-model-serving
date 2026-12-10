from abc import ABC, abstractmethod
from typing import Any


class InferenceRuntime(ABC):
    @abstractmethod
    def load(self, model_path: str, options: dict[str, Any] | None = None) -> None:
        raise NotImplementedError

    @abstractmethod
    def predict(self, inputs: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError
