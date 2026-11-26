from collections import defaultdict
from statistics import mean

from ..bead_kernel.baseline import street_reference, wet_dry_median
from ..night_accuracy.contracts import Assessment
from .contracts import KERNEL_ESTIMATOR, MEDIAN_ESTIMATOR, TRIGGER, ZoneRuling


def mature_replay(assessments):
    """只取回放窗口内已成熟（有观测实绩）的单据，未成熟单据不得参与裁决。"""
    return tuple(item for item in assessments
                 if item.raw.observed and item.raw.outcome is not None)


def median_estimate(store, assessment):
    """历史中位估计：按作业区与干湿面分组，缺组回退到全局训练中位。"""
    return wet_dry_median(store, assessment.raw)


def zone_error_rows(store, assessments, threshold):
    """两套估计在同一批回放实绩上的逐单误差，保证比较口径完全一致。"""
    rows = defaultdict(list)
    for checked in mature_replay(assessments):
        point = checked.raw
        kernel_value = checked.estimate
        median_value = median_estimate(store, checked)
        truth = point.outcome
        rows[point.cohort].append({
            'key': point.key,
            'truth': truth,
            'kernel': kernel_value,
            'median': median_value,
            'kernel_miss': kernel_value < threshold <= truth,
            'median_miss': median_value < threshold <= truth,
        })
    return rows


def adjudicate_zone(zone, rows, threshold=TRIGGER):
    count = len(rows)
    over_line = sum(row['truth'] >= threshold for row in rows)
    if count == 0:
        return ZoneRuling(zone, MEDIAN_ESTIMATOR, '回放窗口没有成熟实绩，保留历史中位',
                          0, 0, None, None, 0, 0)
    kernel_mae = mean(abs(row['truth'] - row['kernel']) for row in rows)
    median_mae = mean(abs(row['truth'] - row['median']) for row in rows)
    kernel_misses = sum(row['kernel_miss'] for row in rows)
    median_misses = sum(row['median_miss'] for row in rows)
    if over_line == 0:
        return ZoneRuling(zone, MEDIAN_ESTIMATOR, '回放没有超线实绩，保留历史中位',
                          count, 0, kernel_mae, median_mae, kernel_misses, median_misses)
    if kernel_misses > median_misses:
        return ZoneRuling(zone, MEDIAN_ESTIMATOR,
                          f'反光核漏查 {kernel_misses} 条多于历史中位 {median_misses} 条，保留历史中位',
                          count, over_line, kernel_mae, median_mae, kernel_misses, median_misses)
    if kernel_mae < median_mae:
        return ZoneRuling(zone, KERNEL_ESTIMATOR,
                          f'漏查未退化且分区平均绝对误差 {kernel_mae:.4f} < {median_mae:.4f}，换用反光核',
                          count, over_line, kernel_mae, median_mae, kernel_misses, median_misses)
    return ZoneRuling(zone, MEDIAN_ESTIMATOR,
                      f'反光核平均绝对误差 {kernel_mae:.4f} 未低于历史中位 {median_mae:.4f}，保留历史中位',
                      count, over_line, kernel_mae, median_mae, kernel_misses, median_misses)


def choose_zone_estimators(training, replay_assessments, threshold=TRIGGER):
    """按回放窗口的同批实绩逐区裁决当班估计器，训练数据只取拟合窗实绩。"""
    store = street_reference(training)
    rows = zone_error_rows(store, replay_assessments, threshold)
    zones = sorted({item.raw.cohort for item in replay_assessments}
                   | {item.cohort for item in training})
    rulings = tuple(adjudicate_zone(zone, rows.get(zone, ()), threshold) for zone in zones)
    choice = {ruling.zone: ruling.chosen for ruling in rulings}
    return rulings, choice, store


def apply_zone_choices(live_assessments, choice, store, *, unknown=MEDIAN_ESTIMATOR):
    """按各区裁决重写当班估计与配套区间；反光核区间随选中的估计保留。

    选中历史中位的分区把点估计换成训练期中位，原区间不再配套，置为空区间；
    未在回放中出现的作业区没有裁决依据，默认保留历史中位。
    """
    adjusted = []
    for checked in live_assessments:
        selected = choice.get(checked.raw.cohort, unknown)
        if selected == KERNEL_ESTIMATOR:
            adjusted.append(checked)
            continue
        estimate = median_estimate(store, checked)
        adjusted.append(Assessment(checked.raw, estimate, None, None, checked.uncertain))
    return tuple(adjusted)
