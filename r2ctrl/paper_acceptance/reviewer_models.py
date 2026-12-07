from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Sequence, Tuple


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-min(value, 40.0)))
    exp_value = math.exp(max(value, -40.0))
    return exp_value / (1.0 + exp_value)


@dataclass
class SparseMLP:
    """Small sparse MLP used for the capacity-matched Direct-IF baseline."""

    hidden_size: int = 2
    epochs: int = 35
    learning_rate: float = 0.035
    l2: float = 1e-5
    seed: int = 0
    input_weights: list[Dict[str, float]] = field(default_factory=list)
    hidden_bias: list[float] = field(default_factory=list)
    output_weights: list[float] = field(default_factory=list)
    output_bias: float = 0.0
    feature_names: set[str] = field(default_factory=set)

    def fit(self, examples: Sequence[Tuple[Dict[str, float], int]]) -> None:
        if not examples:
            return
        self.feature_names = {name for features, _ in examples for name in features}
        self._initialize()
        positives = sum(label for _, label in examples)
        negatives = len(examples) - positives
        pos_weight = negatives / positives if positives else 1.0
        for epoch in range(self.epochs):
            eta = self.learning_rate / math.sqrt(epoch + 1)
            for features, label in examples:
                hidden = self._hidden(features)
                probability = sigmoid(
                    self.output_bias
                    + sum(weight * value for weight, value in zip(self.output_weights, hidden))
                )
                sample_weight = pos_weight if label else 1.0
                output_delta = (probability - label) * sample_weight
                old_output = list(self.output_weights)
                self.output_bias -= eta * output_delta
                for index in range(self.hidden_size):
                    self.output_weights[index] -= eta * (
                        output_delta * hidden[index] + self.l2 * self.output_weights[index]
                    )
                    hidden_delta = output_delta * old_output[index] * (1.0 - hidden[index] ** 2)
                    self.hidden_bias[index] -= eta * hidden_delta
                    weights = self.input_weights[index]
                    for name, value in features.items():
                        old = weights.get(name, 0.0)
                        weights[name] = old - eta * (hidden_delta * value + self.l2 * old)

    def predict_proba_features(self, features: Mapping[str, float]) -> float:
        hidden = self._hidden(features)
        return sigmoid(
            self.output_bias
            + sum(weight * value for weight, value in zip(self.output_weights, hidden))
        )

    @property
    def parameter_count(self) -> int:
        return self.hidden_size * len(self.feature_names) + 2 * self.hidden_size + 1

    def _initialize(self) -> None:
        rng = random.Random(self.seed)
        scale = 0.04
        self.input_weights = [
            {
                name: rng.uniform(-scale, scale)
                for name in sorted(self.feature_names)
            }
            for _ in range(self.hidden_size)
        ]
        self.hidden_bias = [0.0] * self.hidden_size
        self.output_weights = [rng.uniform(-scale, scale) for _ in range(self.hidden_size)]
        self.output_bias = 0.0

    def _hidden(self, features: Mapping[str, float]) -> list[float]:
        if not self.input_weights:
            return [0.0] * self.hidden_size
        return [
            math.tanh(
                self.hidden_bias[index]
                + sum(weights.get(name, 0.0) * value for name, value in features.items())
            )
            for index, weights in enumerate(self.input_weights)
        ]


@dataclass
class MultiTaskSparseMLP:
    """Shared sparse encoder with error, recoverability, and direct-IF heads."""

    hidden_size: int = 4
    epochs: int = 35
    learning_rate: float = 0.025
    l2: float = 1e-5
    seed: int = 0
    input_weights: list[Dict[str, float]] = field(default_factory=list)
    hidden_bias: list[float] = field(default_factory=list)
    output_weights: Dict[str, list[float]] = field(default_factory=dict)
    output_bias: Dict[str, float] = field(default_factory=dict)
    feature_names: set[str] = field(default_factory=set)

    HEADS = ("error", "recoverable", "direct_if")

    def fit(
        self,
        examples: Sequence[Tuple[Dict[str, float], Dict[str, int | None]]],
    ) -> None:
        if not examples:
            return
        self.feature_names = {name for features, _ in examples for name in features}
        self._initialize()
        class_weights = {}
        for head in self.HEADS:
            labels = [targets[head] for _, targets in examples if targets.get(head) is not None]
            positives = sum(int(label) for label in labels)
            negatives = len(labels) - positives
            class_weights[head] = negatives / positives if positives else 1.0

        for epoch in range(self.epochs):
            eta = self.learning_rate / math.sqrt(epoch + 1)
            for features, targets in examples:
                hidden = self._hidden(features)
                deltas: Dict[str, float] = {}
                old_outputs = {head: list(self.output_weights[head]) for head in self.HEADS}
                for head in self.HEADS:
                    label = targets.get(head)
                    if label is None:
                        continue
                    probability = sigmoid(
                        self.output_bias[head]
                        + sum(
                            weight * value
                            for weight, value in zip(self.output_weights[head], hidden)
                        )
                    )
                    sample_weight = class_weights[head] if label else 1.0
                    deltas[head] = (probability - int(label)) * sample_weight

                hidden_deltas = [0.0] * self.hidden_size
                for head, delta in deltas.items():
                    self.output_bias[head] -= eta * delta
                    for index in range(self.hidden_size):
                        hidden_deltas[index] += delta * old_outputs[head][index]
                        current = self.output_weights[head][index]
                        self.output_weights[head][index] = current - eta * (
                            delta * hidden[index] + self.l2 * current
                        )

                for index in range(self.hidden_size):
                    hidden_delta = hidden_deltas[index] * (1.0 - hidden[index] ** 2)
                    self.hidden_bias[index] -= eta * hidden_delta
                    weights = self.input_weights[index]
                    for name, value in features.items():
                        old = weights.get(name, 0.0)
                        weights[name] = old - eta * (hidden_delta * value + self.l2 * old)

    def predict_proba_features(self, features: Mapping[str, float]) -> Dict[str, float]:
        hidden = self._hidden(features)
        return {
            head: sigmoid(
                self.output_bias[head]
                + sum(weight * value for weight, value in zip(self.output_weights[head], hidden))
            )
            for head in self.HEADS
        }

    @property
    def parameter_count(self) -> int:
        return (
            self.hidden_size * len(self.feature_names)
            + self.hidden_size
            + len(self.HEADS) * self.hidden_size
            + len(self.HEADS)
        )

    def _initialize(self) -> None:
        rng = random.Random(self.seed)
        scale = 0.04
        self.input_weights = [
            {
                name: rng.uniform(-scale, scale)
                for name in sorted(self.feature_names)
            }
            for _ in range(self.hidden_size)
        ]
        self.hidden_bias = [0.0] * self.hidden_size
        self.output_weights = {
            head: [rng.uniform(-scale, scale) for _ in range(self.hidden_size)]
            for head in self.HEADS
        }
        self.output_bias = {head: 0.0 for head in self.HEADS}

    def _hidden(self, features: Mapping[str, float]) -> list[float]:
        return [
            math.tanh(
                self.hidden_bias[index]
                + sum(weights.get(name, 0.0) * value for name, value in features.items())
            )
            for index, weights in enumerate(self.input_weights)
        ]


def interaction_features(features: Mapping[str, float]) -> Dict[str, float]:
    output = dict(features)
    tools = _active(features, "tool=")
    domains = _active(features, "domain=")
    uncertainties = _active(features, "uncertainty=")
    arg_keys = sorted(name.split("=", 1)[1] for name in _active(features, "arg_key="))
    history = "history=present" if features.get("has_prior_tool_history", 0.0) else "history=absent"
    arg_pattern = "arg_pattern=" + ("+".join(arg_keys) if arg_keys else "none")
    for tool in tools:
        for uncertainty in uncertainties:
            output[f"interaction:{tool}*{uncertainty}"] = 1.0
        output[f"interaction:{tool}*{history}"] = 1.0
        output[f"interaction:{tool}*{arg_pattern}"] = 1.0
    for domain in domains:
        for tool in tools:
            output[f"interaction:{domain}*{tool}"] = 1.0
    return output


def drop_feature_prefixes(
    features: Mapping[str, float], prefixes: Iterable[str]
) -> Dict[str, float]:
    prefixes = tuple(prefixes)
    return {
        name: value
        for name, value in features.items()
        if not any(name.startswith(prefix) for prefix in prefixes)
    }


def visible_context_features(features: Mapping[str, float]) -> Dict[str, float]:
    keep_exact = {"bias", "has_prior_tool_history", "prior_tool_calls"}
    return {
        name: value
        for name, value in features.items()
        if name in keep_exact or name.startswith("text=")
    }


def _active(features: Mapping[str, float], prefix: str) -> list[str]:
    return sorted(name for name, value in features.items() if value and name.startswith(prefix))
