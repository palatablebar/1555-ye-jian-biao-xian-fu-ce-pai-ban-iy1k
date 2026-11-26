from dataclasses import dataclass

KERNEL_ESTIMATOR = '反光核'
MEDIAN_ESTIMATOR = '历史中位'
WET_SPLIT = 43.0
TRIGGER = 25.0


@dataclass(frozen=True, slots=True)
class ZoneRuling:
    """回放窗口对单个作业区当班估计器的裁决。"""

    zone: str
    chosen: str
    reason: str
    replay_count: int
    over_line: int
    kernel_mae: float | None
    median_mae: float | None
    kernel_misses: int
    median_misses: int

    @property
    def kernel_wins(self):
        return self.chosen == KERNEL_ESTIMATOR

    def evidence(self):
        return {'作业区': self.zone, '当班估计器': self.chosen, '裁决依据': self.reason,
                '回放实绩数': self.replay_count, '实绩超线': self.over_line,
                '反光核平均绝对误差': None if self.kernel_mae is None else round(self.kernel_mae, 4),
                '历史中位平均绝对误差': None if self.median_mae is None else round(self.median_mae, 4),
                '反光核漏查': self.kernel_misses, '历史中位漏查': self.median_misses}
