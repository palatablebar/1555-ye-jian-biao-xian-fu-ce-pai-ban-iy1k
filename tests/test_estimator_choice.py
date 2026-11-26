from types import SimpleNamespace

from linebeads.estimator_choice.contracts import KERNEL_ESTIMATOR, MEDIAN_ESTIMATOR, TRIGGER
from linebeads.estimator_choice.service import (
    adjudicate_zone,
    apply_zone_choices,
    choose_zone_estimators,
    mature_replay,
    median_estimate,
)
from linebeads.night_accuracy.contracts import Assessment


WET = 50.0
DRY = 20.0


def vector(key, cohort, wet, *, outcome=None, observed=True):
    # FeatureVector 只需 key/cohort/input_values（湿面判定取第 3 列）与 outcome/observed。
    return SimpleNamespace(key=key, cohort=cohort, input_values=(0.0, 0.0, wet, 0.0, 0.0, 0.0),
                          outcome=outcome, observed=observed)


def assessment(key, cohort, wet, estimate, outcome, *, observed=True, lower=None, upper=None):
    raw = vector(key, cohort, wet, outcome=outcome, observed=observed)
    return Assessment(raw, estimate, lower, upper, False)


def training_store():
    # 两区各两条干/湿实绩，历史中位分别为 10 与 30；全局中位 20。
    history = (
        vector('T1', '甲区', DRY, outcome=10.0),
        vector('T2', '甲区', WET, outcome=10.0),
        vector('T3', '乙区', DRY, outcome=30.0),
        vector('T4', '乙区', WET, outcome=30.0),
    )
    from linebeads.bead_kernel.baseline import street_reference
    return street_reference(history)


def test_immature_replay_records_never_join_ruling():
    store = training_store()
    checked = [
        assessment('R1', '甲区', DRY, 28.0, 30.0),
        assessment('R2', '甲区', DRY, 12.0, None, observed=False),
        assessment('R3', '甲区', DRY, 12.0, None),
    ]
    rulings, choice, _ = choose_zone_estimators(
        (vector('T1', '甲区', DRY, outcome=10.0),), checked)
    ruling = next(item for item in rulings if item.zone == '甲区')
    assert ruling.replay_count == 1
    assert mature_replay(checked) == (checked[0],)
    assert choice['甲区'] == KERNEL_ESTIMATOR


def test_zone_without_mature_replay_keeps_median():
    store = training_store()
    checked = [assessment('R1', '新区', DRY, 12.0, None, observed=False)]
    ruling = adjudicate_zone('新区', [])
    assert ruling.chosen == MEDIAN_ESTIMATOR and ruling.replay_count == 0
    assert ruling.kernel_mae is None and '没有成熟实绩' in ruling.reason
    rulings, choice, _ = choose_zone_estimators(
        (vector('T1', '甲区', DRY, outcome=10.0),), checked)
    assert choice['新区'] == MEDIAN_ESTIMATOR


def test_zone_without_over_line_actuals_keeps_median_even_if_kernel_mae_lower():
    rows = [{'key': 'R1', 'truth': 10.0, 'kernel': 10.0, 'median': 15.0,
             'kernel_miss': False, 'median_miss': False}]
    ruling = adjudicate_zone('甲区', rows)
    assert ruling.chosen == MEDIAN_ESTIMATOR and ruling.over_line == 0
    assert ruling.kernel_mae < ruling.median_mae
    assert '超线实绩' in ruling.reason


def test_more_missed_inspections_blocks_kernel_even_with_lower_mae():
    # 反光核 MAE 更低（8 vs 10），但漏查 2 条 vs 中位 1 条，高衰减路段会错过复测。
    rows = [
        {'key': 'R1', 'truth': 30.0, 'kernel': 20.0, 'median': 24.0,
         'kernel_miss': True, 'median_miss': True},
        {'key': 'R2', 'truth': 28.0, 'kernel': 22.0, 'median': 26.0,
         'kernel_miss': True, 'median_miss': False},
        {'key': 'R3', 'truth': 12.0, 'kernel': 12.0, 'median': 0.0,
         'kernel_miss': False, 'median_miss': False},
    ]
    ruling = adjudicate_zone('甲区', rows)
    kernel_mae = sum(abs(r['truth'] - r['kernel']) for r in rows) / 3
    median_mae = sum(abs(r['truth'] - r['median']) for r in rows) / 3
    assert kernel_mae < median_mae
    assert ruling.chosen == MEDIAN_ESTIMATOR
    assert ruling.kernel_misses == 2 and ruling.median_misses == 1
    assert '漏查' in ruling.reason


def test_kernel_switches_only_when_mae_drops_without_miss_regression():
    rows = [
        {'key': 'R1', 'truth': 30.0, 'kernel': 28.0, 'median': 20.0,
         'kernel_miss': False, 'median_miss': True},
        {'key': 'R2', 'truth': 12.0, 'kernel': 12.0, 'median': 18.0,
         'kernel_miss': False, 'median_miss': False},
    ]
    ruling = adjudicate_zone('甲区', rows)
    assert ruling.chosen == KERNEL_ESTIMATOR and ruling.kernel_wins
    assert ruling.kernel_mae < ruling.median_mae
    assert ruling.kernel_misses <= ruling.median_misses


def test_equal_mae_keeps_median():
    rows = [
        {'key': 'R1', 'truth': 30.0, 'kernel': 28.0, 'median': 28.0,
         'kernel_miss': False, 'median_miss': False},
    ]
    assert adjudicate_zone('甲区', rows).chosen == MEDIAN_ESTIMATOR


def test_both_estimators_score_the_same_replay_batch():
    store = training_store()
    checked = [
        assessment('R1', '甲区', DRY, 12.0, 10.0),
        assessment('R2', '乙区', WET, 28.0, 30.0),
    ]
    from linebeads.estimator_choice.service import zone_error_rows
    rows = zone_error_rows(store, checked, TRIGGER)
    assert set(rows) == {'甲区', '乙区'}
    assert rows['甲区'][0]['median'] == 10.0
    assert rows['乙区'][0]['median'] == 30.0
    # 同一行同时携带两套估计与同一条实绩，杜绝口径漂移。
    assert rows['甲区'][0]['truth'] == 10.0
    assert rows['甲区'][0]['kernel'] == 12.0


def test_apply_zone_choices_rewrites_estimates_and_intervals():
    store = training_store()
    live = [
        assessment('L1', '甲区', DRY, 22.0, None, lower=18.0, upper=26.0),
        assessment('L2', '乙区', WET, 40.0, None, lower=35.0, upper=45.0),
        assessment('L3', '新区', DRY, 9.0, None, lower=5.0, upper=13.0),
    ]
    choice = {'甲区': KERNEL_ESTIMATOR, '乙区': MEDIAN_ESTIMATOR}
    adjusted = apply_zone_choices(live, choice, store)
    kernel_row, median_row, unknown_row = adjusted
    assert kernel_row.estimate == 22.0 and (kernel_row.lower, kernel_row.upper) == (18.0, 26.0)
    assert median_row.estimate == 30.0 and median_row.lower is None and median_row.upper is None
    # 无回放裁决的未知分区默认回退历史中位（全局训练中位）。
    assert unknown_row.estimate == median_estimate(store, unknown_row)
    assert unknown_row.lower is None


def test_evidence_row_carries_full_ruling_basis():
    ruling = adjudicate_zone('甲区', [
        {'key': 'R1', 'truth': 30.0, 'kernel': 28.0, 'median': 20.0,
         'kernel_miss': False, 'median_miss': True}])
    evidence = ruling.evidence()
    assert evidence['作业区'] == '甲区' and evidence['当班估计器'] == KERNEL_ESTIMATOR
    assert evidence['回放实绩数'] == 1 and evidence['实绩超线'] == 1
    assert evidence['反光核漏查'] == 0 and evidence['历史中位漏查'] == 1
