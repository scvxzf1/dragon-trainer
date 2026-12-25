"""MOSS-Image 单窗口自适应 clean 占比。仅接受 Python 标量。

参考上游 f91a5a9 的来源分桶、步长和衰减。这里的 Welch z 比较同窗的
原生 clean 与 noisy，不比较跨窗增量。混合 clean 的组成受控制器影响，只作诊断。
"""

import math
import sys
from dataclasses import asdict, dataclass

_BUCKETS = ("native_clean", "mix_clean", "noisy")
_SCHEMA = "moss_image.adaptive_sigma"
_VERSION = 1
_SE_FLOOR = 1e-6
_Z_GAIN = 0.01
_STEP_UP = 0.015
_STEP_DOWN = 0.02


def _check_finite(name: str, value: float) -> None:
    if type(value) not in (int, float) or not -sys.float_info.max <= value <= sys.float_info.max:
        raise ValueError(f"{name} must be a finite number")


def _sample_is_finite(name: str, value: float, upper: float) -> bool:
    """仅非有限浮点数可跳过。类型错误和有限值越界必须报告。"""
    if type(value) is float and not math.isfinite(value):
        return False
    if type(value) not in (int, float) or not 0 <= value <= upper:
        raise ValueError(f"Invalid {name} sample")
    return True


def _check_base(base_clean_share: float) -> None:
    _check_finite("base_clean_share", base_clean_share)
    if not 0 <= base_clean_share < 1:
        raise ValueError("base_clean_share must be in [0, 1)")


def _check_fields(value: dict, expected) -> None:
    if type(value) is not dict or value.keys() != set(expected):
        raise ValueError("Invalid adaptive sigma state fields")


def _checked_count(value: int) -> int:
    if type(value) is not int or not 0 <= value <= sys.maxsize:
        raise ValueError("Invalid adaptive sigma sample count")
    return value


def compute_mixture_probability(target_clean_share: float, base_clean_share: float) -> float:
    """解 target = (1-q) * base + q。只添加 clean 样本无法降低原生占比。"""
    _check_base(base_clean_share)
    _check_finite("target_clean_share", target_clean_share)
    q = (target_clean_share - base_clean_share) / (1.0 - base_clean_share)
    return min(1.0, max(0.0, q))


@dataclass(frozen=True)
class AdaptiveSigmaConfig:
    """显式指定原生分布的 clean 概率，目标上下限默认与 R37 对齐。"""

    base_clean_share: float
    min_clean_share: float = 0.12
    max_clean_share: float = 0.38
    bias_clamp: float = 0.08
    decay: float = 0.95
    z_threshold: float = 2.0
    min_samples_per_bucket: int = 16
    eps: float = 1e-8

    def __post_init__(self) -> None:
        _check_base(self.base_clean_share)
        for name in ("min_clean_share", "max_clean_share", "bias_clamp", "decay", "z_threshold", "eps"):
            _check_finite(name, getattr(self, name))
        if not 0 <= self.min_clean_share <= self.max_clean_share <= 1:
            raise ValueError("Expected 0 <= min_clean_share <= max_clean_share <= 1")
        if not 0 < self.bias_clamp <= 1:
            raise ValueError("bias_clamp must be in (0, 1]")
        if not 0 <= self.decay <= 1:
            raise ValueError("decay must be in [0, 1]")
        if self.z_threshold <= 0:
            raise ValueError("z_threshold must be positive")
        if type(self.min_samples_per_bucket) is not int or not 2 <= self.min_samples_per_bucket <= sys.maxsize:
            raise ValueError("min_samples_per_bucket must be an integer in [2, sys.maxsize]")
        if not 0 < self.eps <= 1:
            raise ValueError("eps must be in (0, 1]")


@dataclass(frozen=True)
class BucketStats:
    """log loss 的均值和样本标准差。空桶均值为 None，不足两项时标准差记为零。"""

    count: int
    mean: float | None
    std: float


@dataclass(frozen=True)
class AdaptiveSigmaWindowStats:
    native_clean: BucketStats
    mix_clean: BucketStats
    noisy: BucketStats
    welch_z: float | None
    triggered: bool
    old_bias: float
    new_bias: float
    skipped_nonfinite: int
    target_clean_share: float
    mixture_prob: float


@dataclass
class _Moments:
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def add(self, value: float) -> None:
        # Welford: m2 是相对于当前均值的离差平方和。
        self.count = _checked_count(self.count + 1)
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)

    def stats(self) -> BucketStats:
        std = math.sqrt(self.m2 / (self.count - 1)) if self.count > 1 else 0.0
        return BucketStats(self.count, self.mean if self.count else None, std)

    @classmethod
    def from_state(cls, state: dict, eps: float) -> "_Moments":
        _check_fields(state, ("count", "mean", "m2"))
        count, mean, m2 = _checked_count(state["count"]), state["mean"], state["m2"]
        _check_finite("mean", mean)
        _check_finite("m2", m2)
        low, high = math.log(eps), math.log(sys.float_info.max)
        if (count == 0 and mean != 0) or (count > 0 and not low <= mean <= high):
            raise ValueError("Invalid log loss mean")
        if m2 < 0 or (count < 2 and m2 != 0):
            raise ValueError("Invalid log loss m2")
        # Bhatia–Davis 上界约束总体方差。均值贴近端点时允许浮点舍入。
        if count > 1:
            variance, bound = m2 / count, (mean - low) * (high - mean)
            if variance > bound and not math.isclose(variance, bound, abs_tol=math.ulp((high - low) ** 2)):
                raise ValueError("Log loss m2 exceeds the bound for its mean")
        return cls(count, mean, m2)


class AdaptiveSigmaController:
    """由调用方显式划分窗口。正 z 表示原生 clean 的平均 log loss 更大。

    每个实例由单个调用方更新。并发 worker 应各自持有实例，或由主进程统一收样。
    """

    def __init__(self, config: AdaptiveSigmaConfig) -> None:
        if not isinstance(config, AdaptiveSigmaConfig):
            raise TypeError("Expected AdaptiveSigmaConfig")
        self.config = config
        self._bias = 0.0
        self._reset_window()

    @property
    def bias(self) -> float:
        return self._bias

    def _reset_window(self) -> None:
        self._buckets = {name: _Moments() for name in _BUCKETS}
        self._skipped_nonfinite = 0

    def observe(self, sigma: float, loss: float, *, is_mixture: bool = False) -> None:
        """按最终 sigma 路由。混合来源若最终落在 (0.5, 1]，仍计入 noisy。"""
        if type(is_mixture) is not bool:
            raise ValueError("is_mixture must be a bool")
        valid_sigma = _sample_is_finite("sigma", sigma, 1.0)
        valid_loss = _sample_is_finite("loss", loss, sys.float_info.max)
        if not valid_sigma or not valid_loss:
            self._skipped_nonfinite = _checked_count(self._skipped_nonfinite + 1)
            return
        bucket = "noisy"
        if sigma <= 0.5:
            bucket = "mix_clean" if is_mixture else "native_clean"
        self._buckets[bucket].add(math.log(max(loss, self.config.eps)))

    def step_window(self, target_clean_share: float) -> AdaptiveSigmaWindowStats:
        """结算并清空本窗。入参为未加偏置的调度目标，返回加偏置并限幅后的目标。

        每窗衰减一次。任一目标桶不足两项时 z 为 None，不满足双门控时仅衰减。
        """
        _check_finite("target_clean_share", target_clean_share)
        if not 0 <= target_clean_share <= 1:
            raise ValueError("target_clean_share must be in [0, 1]")
        cfg = self.config
        native, mixed, noisy = (self._buckets[name].stats() for name in _BUCKETS)
        count = min(native.count, noisy.count)
        z = None
        if count >= 2:
            assert native.mean is not None and noisy.mean is not None
            se = math.sqrt(native.std**2 / native.count + noisy.std**2 / noisy.count)
            z = (native.mean - noisy.mean) / max(se, _SE_FLOOR)

        old_bias = self._bias
        bias = old_bias * cfg.decay
        triggered = False
        if count >= cfg.min_samples_per_bucket and z is not None and abs(z) > cfg.z_threshold:
            triggered = True
            magnitude = _Z_GAIN * (abs(z) - cfg.z_threshold)
            bias += min(_STEP_UP, magnitude) if z > 0 else -min(_STEP_DOWN, magnitude)
        self._bias = min(cfg.bias_clamp, max(-cfg.bias_clamp, bias))
        target = min(cfg.max_clean_share, max(cfg.min_clean_share, target_clean_share + self._bias))
        result = AdaptiveSigmaWindowStats(
            native_clean=native,
            mix_clean=mixed,
            noisy=noisy,
            welch_z=z,
            triggered=triggered,
            old_bias=old_bias,
            new_bias=self._bias,
            skipped_nonfinite=self._skipped_nonfinite,
            target_clean_share=target,
            mixture_prob=compute_mixture_probability(target, cfg.base_clean_share),
        )
        self._reset_window()
        return result

    def state_dict(self) -> dict:
        """包含未结算窗口的 Welford 累积量，不与控制器共享可变对象。"""
        return {
            "schema": _SCHEMA,
            "version": _VERSION,
            "config": asdict(self.config),
            "bias": self._bias,
            "buckets": {name: asdict(bucket) for name, bucket in self._buckets.items()},
            "skipped_nonfinite": self._skipped_nonfinite,
        }

    def load_state_dict(self, state: dict) -> None:
        """仅接受相同配置和版本，所有字段验证通过后再替换状态。"""
        _check_fields(state, ("schema", "version", "config", "bias", "buckets", "skipped_nonfinite"))
        schema, version = state["schema"], state["version"]
        if type(schema) is not str or schema != _SCHEMA or type(version) is not int or version != _VERSION:
            raise ValueError("Unsupported adaptive sigma state schema or version")
        _check_fields(state["config"], asdict(self.config))
        if AdaptiveSigmaConfig(**state["config"]) != self.config:
            raise ValueError("Adaptive sigma config mismatch")
        bias, skipped = state["bias"], _checked_count(state["skipped_nonfinite"])
        _check_finite("bias", bias)
        if abs(bias) > self.config.bias_clamp:
            raise ValueError("Invalid adaptive sigma bias")
        _check_fields(state["buckets"], _BUCKETS)
        buckets = {name: _Moments.from_state(state["buckets"][name], self.config.eps) for name in _BUCKETS}
        self._bias, self._skipped_nonfinite, self._buckets = bias, skipped, buckets
