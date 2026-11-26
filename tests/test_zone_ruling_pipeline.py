from linebeads.pipeline import execute, open_fixture, preview


def _rulings(report):
    return [row for row in report['sections'][4]['records'] if '当班估计器' in row]


def test_every_zone_gets_a_traceable_estimator_ruling():
    report = preview()
    rulings = _rulings(report)
    replay_zones = {row['作业区'] for row in rulings}
    live_zones = {row['zone'] for row in report['rows']}
    # 回放出现过的每个作业区都能在夜测回放环节查到裁决依据。
    assert replay_zones <= live_zones | set()
    for row in rulings:
        assert row['当班估计器'] in {'反光核', '历史中位'}
        assert row['裁决依据'] and row['回放实绩数'] >= 0
        assert set(row) >= {'作业区', '当班估计器', '裁决依据', '回放实绩数', '实绩超线',
                            '反光核平均绝对误差', '历史中位平均绝对误差', '反光核漏查', '历史中位漏查'}


def test_scheduling_uses_the_selected_zone_estimator():
    report = preview()
    choice = {row['作业区']: row['当班估计器'] for row in _rulings(report)}
    for row in report['rows']:
        assert row['estimator'] == choice.get(row['zone'], '历史中位')
        if row['estimator'] == '历史中位':
            # 历史中位没有配套校准区间，排班区间留空，而不是沿用反光核区间。
            assert row['interval'] == '–'
        else:
            assert row['interval'] != '–'


def test_zone_without_over_line_actuals_keeps_median_on_sample():
    report = preview()
    quiet = next(row for row in _rulings(report) if row['实绩超线'] == 0)
    assert quiet['当班估计器'] == '历史中位'
    assert '超线实绩' in quiet['裁决依据']


def test_replay_rulings_ignore_future_live_outcomes():
    before = preview()
    dataset = open_fixture()
    entries = [dict(row) for row in dataset['records']]
    contact = next(row for row in entries if row['day'] == 88)
    contact['result_day'] = 94
    contact['outcome'] = 1
    after = execute(entries)
    # 当班实绩在回放窗口之后成熟，不允许回流改变分区裁决。
    assert _rulings(after) == _rulings(before)
    assert after['feature_stamp'] == before['feature_stamp']
    # 但批次指纹与运行凭证仍反映数据变化。
    assert after['sample_hash'] != before['sample_hash']
    assert after['run_id'] != before['run_id']


def test_estimator_choice_enters_policy_fingerprint():
    left = preview(12, 'balanced')
    right = preview(33, 'focus')
    assert left['policy_hash'] != right['policy_hash']
