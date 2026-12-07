from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


FeatureDict = Dict[str, float]


@dataclass
class MulticlassPerceptron:
    labels: List[str]
    epochs: int = 8
    weights: Dict[str, Dict[str, float]] = field(default_factory=dict)
    verify_threshold: Optional[float] = None
    disable_defer: bool = False

    def __post_init__(self) -> None:
        for label in self.labels:
            self.weights.setdefault(label, {})

    def fit(self, examples: Iterable[Tuple[FeatureDict, str]]) -> None:
        examples_list = list(examples)
        for _ in range(self.epochs):
            for features, gold in examples_list:
                pred = self.predict(features)
                if pred == gold:
                    continue
                self._add(gold, features, scale=1.0)
                self._add(pred, features, scale=-1.0)

    def predict(self, features: FeatureDict) -> str:
        scored = [(self._score(label, features), label) for label in self.labels]
        scored.sort(reverse=True)
        return scored[0][1]

    def _score(self, label: str, features: FeatureDict) -> float:
        weights = self.weights[label]
        return sum(weights.get(name, 0.0) * value for name, value in features.items())

    def _add(self, label: str, features: FeatureDict, scale: float) -> None:
        weights = self.weights[label]
        for name, value in features.items():
            weights[name] = weights.get(name, 0.0) + scale * value

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps(
                {
                    "labels": self.labels,
                    "epochs": self.epochs,
                    "weights": self.weights,
                    "verify_threshold": self.verify_threshold,
                    "disable_defer": self.disable_defer,
                },
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "MulticlassPerceptron":
        data = json.loads(path.read_text(encoding="utf-8"))
        model = cls(labels=list(data["labels"]), epochs=int(data.get("epochs", 0)))
        model.weights = {
            label: {name: float(value) for name, value in weights.items()}
            for label, weights in data["weights"].items()
        }
        if data.get("verify_threshold") is not None:
            model.verify_threshold = float(data["verify_threshold"])
        model.disable_defer = bool(data.get("disable_defer", False))
        return model
