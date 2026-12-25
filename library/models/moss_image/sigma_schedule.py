"""MOSS-Image Clean-end 低噪声采样占比，步号从 0 开始。

数值参数只接收 Python int/float，不隐式读取张量或转换设备。

port(upstream): cnmlgbdrnm-prog/moss-image-lora-trainer@3c74dfb
"""

import math
from dataclasses import asdict, dataclass


def _check_finite(name: str, value: float) -> None:
    if type(value) is int:
        return
    if type(value) is not float or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")


@dataclass(frozen=True)
class CleanEndScheduleConfig:
    """每 cycle_epochs 个 epoch 重复一次，0 保留旧版单次曲线。"""

    cycle_epochs: int = 2
    clean_end_min: float = 0.12
    clean_end_max: float = 0.38
    breathe_enabled: bool = True
    effective_batch: float = 1.0

    def __post_init__(self) -> None:
        if type(self.cycle_epochs) is not int or not 0 <= self.cycle_epochs <= 100:
            raise ValueError("cycle_epochs must be an integer in [0, 100]")
        if type(self.breathe_enabled) is not bool:
            raise ValueError("breathe_enabled must be a bool")
        _check_finite("clean_end_min", self.clean_end_min)
        _check_finite("clean_end_max", self.clean_end_max)
        _check_finite("effective_batch", self.effective_batch)
        if not 0.11 <= self.clean_end_min <= self.clean_end_max <= 0.48:
            raise ValueError("Expected 0.11 <= clean_end_min <= clean_end_max <= 0.48")
        if self.effective_batch <= 0:
            raise ValueError("effective_batch must be positive")

    def clamp_share(self, share: float) -> float:
        _check_finite("share", share)
        return min(self.clean_end_max, max(self.clean_end_min, share))


@dataclass(frozen=True)
class CleanEndPhase:
    phase: str
    global_progress: float
    cycle_progress: float
    cycle_steps: int
    cycle_step: int
    base_share: float
    breathe_active: bool


def _check_position(step: int, total_steps: int, steps_per_epoch: int, config: CleanEndScheduleConfig) -> None:
    if not isinstance(config, CleanEndScheduleConfig):
        raise TypeError("config must be a CleanEndScheduleConfig")
    if type(total_steps) is not int or total_steps <= 0:
        raise ValueError("total_steps must be a positive integer")
    if type(steps_per_epoch) is not int or steps_per_epoch <= 0:
        raise ValueError("steps_per_epoch must be a positive integer")
    if type(step) is not int or not 0 <= step <= total_steps:
        raise ValueError("step must be an integer in [0, total_steps]")


def _cosine(p: float, start: float, end: float, low: float, high: float) -> float:
    u = (p - start) / (end - start)
    return low + (high - low) * (1 - math.cos(math.pi * u)) / 2


def resolve_clean_end_phase(
    step: int, *, total_steps: int, steps_per_epoch: int, config: CleanEndScheduleConfig
) -> CleanEndPhase:
    """解析全局及轮内进度。base_share 为呼吸回拉和自适应偏置之前的目标。"""
    _check_position(step, total_steps, steps_per_epoch, config)
    low, high = config.clean_end_min, config.clean_end_max
    if config.cycle_epochs:
        cycle_steps = config.cycle_epochs * steps_per_epoch
        cycle_step = step % cycle_steps
        ramp, detail, cool = 0.10, 0.25, 0.80
        end_share = low
    else:
        cycle_steps, cycle_step = total_steps, step
        ramp, detail, cool = (0.15, 0.35, 0.90) if total_steps < 200 else (0.30, 0.55, 0.90)
        end_share = config.clamp_share(0.28)

    p = cycle_step / cycle_steps
    if p < ramp:
        phase, base = "structure", low
    elif p < detail:
        phase, base = "ramp", _cosine(p, ramp, detail, low, high)
    elif p < cool:
        phase, base = "detail", high
    else:
        phase, base = "cool", _cosine(p, cool, 1.0, high, end_share)

    # 启用门槛看全程曝光量，周期与偏移只看本轮。
    breathe = False
    exposures_ok = total_steps >= 150 or total_steps * config.effective_batch >= 1200
    if config.breathe_enabled and phase == "detail" and exposures_ok:
        period = max(20, int(cycle_steps * 0.15))
        length = max(4, int(cycle_steps * 0.04))
        offset = cycle_step - int(detail * cycle_steps)
        breathe = offset >= 0 and offset % period >= period - length
    return CleanEndPhase(phase, step / total_steps, p, cycle_steps, cycle_step, base, breathe)


def clean_end_sigma_bias(
    step: int, *, total_steps: int, steps_per_epoch: int, config: CleanEndScheduleConfig, adaptive_bias: float = 0.0
) -> float:
    """返回最终低噪声采样占比。先回拉，再叠加限幅至 ±0.08 的外部偏置。"""
    _check_finite("adaptive_bias", adaptive_bias)
    phase = resolve_clean_end_phase(step, total_steps=total_steps, steps_per_epoch=steps_per_epoch, config=config)
    base = config.clamp_share(0.15) if phase.breathe_active else phase.base_share
    if phase.phase in ("ramp", "detail"):
        base += min(0.08, max(-0.08, adaptive_bias))
    return config.clamp_share(base)


@dataclass
class CleanEndScheduleState:
    """step 指向下一步。轮内位置和呼吸窗口由步号推导，无需额外保存。"""

    total_steps: int
    steps_per_epoch: int
    config: CleanEndScheduleConfig = CleanEndScheduleConfig()
    step: int = 0
    adaptive_bias: float = 0.0

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        _check_position(self.step, self.total_steps, self.steps_per_epoch, self.config)
        _check_finite("adaptive_bias", self.adaptive_bias)

    def next_bias(self) -> float:
        self._validate()
        if self.step == self.total_steps:
            raise StopIteration("Clean-end schedule exhausted")
        target = clean_end_sigma_bias(
            self.step,
            total_steps=self.total_steps,
            steps_per_epoch=self.steps_per_epoch,
            config=self.config,
            adaptive_bias=self.adaptive_bias,
        )
        self.step += 1
        return target

    def state_dict(self) -> dict:
        self._validate()
        return asdict(self)

    def load_state_dict(self, state: dict) -> None:
        """完整校验后才更新游标和偏置，拒绝改变曲线或步数的断点。"""
        if not isinstance(state, dict) or state.keys() != asdict(self).keys():
            raise ValueError("Invalid Clean-end schedule state fields")
        saved = state["config"]
        if not isinstance(saved, dict) or saved.keys() != asdict(self.config).keys():
            raise ValueError("Invalid Clean-end schedule config fields")
        restored = CleanEndScheduleState(**{**state, "config": CleanEndScheduleConfig(**saved)})
        if (
            restored.config != self.config
            or restored.total_steps != self.total_steps
            or restored.steps_per_epoch != self.steps_per_epoch
        ):
            raise ValueError("Clean-end schedule mismatch")
        self.step, self.adaptive_bias = restored.step, restored.adaptive_bias
