from math import isclose

from worlddraft_eval.report import tables as T, composite as C

CELLS = T.CELLS
BASE = {
    'DF_count_global_accuracy': .8, 'DF_count_local_accuracy': .9, 'bbox_iou': .7,
    'track_matched_coverage': .6, 'ISR': .5, 'EventTimingCoverage': .4,
    'RotErr_deg_mean': 36, 'TransErr_rel_mean': .5,
    'RF_total': .8, 'AP_total': .9, 'image_quality': .6, 'aesthetic_quality': .8,
    'SL_color': .2,
}


def dataset(model='m', cases=('A01',), changes=None):
    """Flat per-video values in every cell; changes maps a metric or (metric, cell) to a value."""
    changes = changes or {}
    values = {}
    for case in cases:
        for cell in CELLS:
            for metric, v in BASE.items():
                if metric == 'SL_color' and not cell.endswith('AC'):
                    continue
                values[model, case, cell, metric] = changes.get((metric, cell), changes.get(metric, v))
    return values


def test_flat_scores_follow_the_paper_formulas(monkeypatch):
    monkeypatch.setattr(T, 'CASES', ['A01'])
    scores, per_cell, families = C.compute(dataset(), ['m'])
    s = scores['m']
    # E = .25*80 + .25*90 + .5*70 = 77.5, M = .25*60 + .5*50 + .25*40 = 50,
    # K = 100[1 - .5*(36/180 + .5/2)] = 77.5, WP = .4*77.5 + .4*50 + .2*77.5 = 66.5
    assert isclose(per_cell['m']['P1_AN']['E'], 77.5)
    assert isclose(per_cell['m']['P1_AN']['M'], 50)
    assert isclose(per_cell['m']['P1_AN']['K'], 77.5)
    assert isclose(s['preservation'], 66.5)
    assert isclose(s['realization'], 80)
    assert isclose(s['quality'], 70)
    assert isclose(s['persistence'], 90)
    assert all(isclose(s[k], 0) for k in ['structure', 'appearance', 'binding'])
    assert isclose(s['adherence'], 80) and isclose(s['retention'], 90)
    assert isclose(s['penalty'], 0) and isclose(s['leakage'], 20)
    assert isclose(s['robustness'], 87.5)
    grid = 100 * .665 ** .40 * .8 ** .20 * .9 ** .30 * .7 ** .10
    assert isclose(per_cell['m']['P2_AC']['S'], grid)
    assert isclose(s['rendering'], grid)
    assert isclose(s['granularity'], 50)
    assert isclose(s['overall'], .50 * grid + .25 * 50 + .25 * 87.5)
    assert set(families.values()) == {1}


def test_granularity_gains_and_clipped_penalty(monkeypatch):
    monkeypatch.setattr(T, 'CASES', ['A01'])
    values = dataset(changes={('RF_total', 'P0_AN'): .5, ('RF_total', 'P2_AN'): .9,
                              ('bbox_iou', 'P0_AN'): .2, ('bbox_iou', 'P2_AN'): .7,
                              ('AP_total', 'P0_AN'): .7, ('AP_total', 'P2_AN'): .9,
                              ('RF_total', 'P1_AA'): .7})
    s = C.compute(values, ['m'])[0]['m']
    # WP(P0_AN) = .4*(.25*80+.25*90+.5*20) + .4*50 + .2*77.5 = 56.5
    assert isclose(s['structure'], 10) and isclose(s['appearance'], 40) and isclose(s['binding'], 20)
    assert isclose(s['granularity'], 50 + 70 / 6)
    assert isclose(s['penalty'], -10)
    # a negative penalty is clipped at zero, not rewarded
    assert isclose(s['robustness'], .25 * (80 + 90 + 100 + 80))
    values[('m', 'A01', 'P1_AA', 'RF_total')] = .9
    s = C.compute(values, ['m'])[0]['m']
    assert isclose(s['penalty'], 10)
    assert isclose(s['robustness'], .25 * (80 + 90 + 90 + 80))


def test_missing_inputs_stay_missing(monkeypatch):
    monkeypatch.setattr(T, 'CASES', ['A01'])
    values = dataset()
    del values[('m', 'A01', 'P1_AN', 'ISR')]
    s = C.compute(values, ['m'])[0]['m']
    assert s['preservation'] is None and s['structure'] is None
    assert s['rendering'] is None and s['granularity'] is None and s['overall'] is None
    # the other perspectives do not depend on ISR
    assert isclose(s['realization'], 80) and isclose(s['quality'], 70) and isclose(s['persistence'], 90)
    assert isclose(s['robustness'], 87.5)


def test_shared_cohort_covers_every_compared_model(monkeypatch):
    monkeypatch.setattr(T, 'CASES', ['A01'])
    values = dataset('m')
    values.update(dataset('n'))
    del values[('n', 'A01', 'P2_AC', 'ISR')]
    scores, _, families = C.compute(values, ['m', 'n'])
    assert families['ISR'] == 0
    for model in ('m', 'n'):
        assert scores[model]['preservation'] is None and scores[model]['overall'] is None
        assert isclose(scores[model]['realization'], 80)


def test_leakage_cohort_is_the_p1_ac_cell(monkeypatch):
    monkeypatch.setattr(T, 'CASES', ['A01'])
    values = dataset()
    del values[('m', 'A01', 'P0_AC', 'SL_color')]
    scores, _, families = C.compute(values, ['m'])
    assert families['SL_color'] == 1
    assert isclose(scores['m']['leakage'], 20)


def test_zero_is_a_score_not_a_missing_value(monkeypatch):
    monkeypatch.setattr(T, 'CASES', ['A01'])
    values = dataset(changes={'RF_total': 0})
    s = C.compute(values, ['m'])[0]['m']
    assert isclose(s['realization'], 0) and isclose(s['rendering'], 0)
    assert isclose(s['robustness'], .25 * (0 + 90 + 100 + 80))
    assert isclose(s['overall'], .25 * 50 + .25 * .25 * (0 + 90 + 100 + 80))


def test_camera_endpoints_map_to_zero_and_hundred(monkeypatch):
    monkeypatch.setattr(T, 'CASES', ['A01'])
    worst = C.compute(dataset(changes={'RotErr_deg_mean': 180, 'TransErr_rel_mean': 2}), ['m'])[1]['m']['P1_AN']
    best = C.compute(dataset(changes={'RotErr_deg_mean': 0, 'TransErr_rel_mean': 0}), ['m'])[1]['m']['P1_AN']
    assert isclose(worst['K'], 0) and isclose(worst['WP'], .4 * 77.5 + .4 * 50)
    assert isclose(best['K'], 100) and isclose(best['WP'], .4 * 77.5 + .4 * 50 + .2 * 100)
