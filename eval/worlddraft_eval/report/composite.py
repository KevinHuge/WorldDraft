"""Composite scores of the paper (supplementary section on the evaluation suite).

World Preservation WP, Rendering Fidelity RF, Visual Quality VQ, Appearance Persistence AP,
the granularity gains Structure / Appearance / Binding, the conflict metrics Adherence / Retention /
Penalty / Leakage, and the composite Rendering R, Granularity G, Conflict Robustness C_rob and Overall.

Every input is a per-cell mean over the families that all compared models complete in every cell the
composite uses for it: the nine grid cells for WP, RF, VQ and AP; the single cell P1_AC for Leakage.
Missing scores stay missing and are never counted as zero.
"""
import html
from datetime import datetime, timezone
from statistics import mean

from worlddraft_eval.report import tables as B, results as P

GRID_METRICS = (B.ENTITY_METRICS + B.MOTION_METRICS
                + ['RotErr_deg_mean', 'TransErr_rel_mean', 'RF_total', 'AP_total', 'image_quality', 'aesthetic_quality'])
FIELDS = ['preservation', 'realization', 'quality', 'persistence', 'structure', 'appearance', 'binding',
          'adherence', 'retention', 'penalty', 'leakage', 'rendering', 'granularity', 'robustness', 'overall']
HEADERS = ['Model', 'Preservation (WP)', 'Realization (RF)', 'Quality (VQ)', 'Persistence (AP)',
           'Structure', 'Appearance', 'Binding', 'Adherence', 'Retention', 'Penalty', 'Leakage',
           'R', 'G', 'C_rob', 'Overall']


def _cell_levels(values, models, metric, cells):
    """Per-model, per-cell mean over the families all `models` complete in `cells`."""
    cohort = B.cohort(values, models, metric, cells)
    return {model: {cell: B.level(values, model, cohort, cell, metric) for cell in cells} for model in models}, len(cohort)


def _sum(terms):
    """Weighted sum; None when any term is missing."""
    return None if any(v is None for _, v in terms) else sum(w * v for w, v in terms)


def _sub(a, b):
    return None if a is None or b is None else a - b


def _grid(levels):
    return None if any(levels.get(c) is None for c in B.CELLS) else mean(levels[c] for c in B.CELLS)


def _geometric(wp, rf, ap, vq):
    if any(v is None or v < 0 for v in (wp, rf, ap, vq)):
        return None
    return 100 * (wp / 100) ** 0.40 * (rf / 100) ** 0.20 * (ap / 100) ** 0.30 * (vq / 100) ** 0.10


def compute(values, models):
    """Composite scores for `models`.

    Returns (scores, per_cell, families): scores[model] maps FIELDS to a value or None; per_cell[model][cell]
    maps E, M, K, WP, RF, VQ, AP, S to values or None; families maps each input metric to its family count.
    """
    level, families = {}, {}
    for metric in GRID_METRICS:
        level[metric], families[metric] = _cell_levels(values, models, metric, B.CELLS)
    level['SL_color'], families['SL_color'] = _cell_levels(values, models, 'SL_color', ['P1_AC'])

    scores, per_cell = {}, {}
    for model in models:
        def g(metric, cell):
            return level[metric][model][cell]

        E = {c: _sum([(0.25, g('DF_count_global_accuracy', c)), (0.25, g('DF_count_local_accuracy', c)),
                      (0.50, g('bbox_iou', c))]) for c in B.CELLS}
        M = {c: _sum([(0.25, g('track_matched_coverage', c)), (0.50, g('ISR', c)),
                      (0.25, g('EventTimingCoverage', c))]) for c in B.CELLS}
        K = {}
        for c in B.CELLS:
            rot, trans = g('RotErr_deg_mean', c), g('TransErr_rel_mean', c)
            K[c] = None if rot is None or trans is None else 100 * (1 - 0.5 * (rot / 180 + trans / 2))
        WP = {c: _sum([(0.40, E[c]), (0.40, M[c]), (0.20, K[c])]) for c in B.CELLS}
        RF = {c: g('RF_total', c) for c in B.CELLS}
        VQ = {c: _sum([(0.5, g('image_quality', c)), (0.5, g('aesthetic_quality', c))]) for c in B.CELLS}
        AP = {c: g('AP_total', c) for c in B.CELLS}
        S = {c: _geometric(WP[c], RF[c], AP[c], VQ[c]) for c in B.CELLS}
        per_cell[model] = {c: dict(E=E[c], M=M[c], K=K[c], WP=WP[c], RF=RF[c], VQ=VQ[c], AP=AP[c], S=S[c])
                           for c in B.CELLS}

        wp, rf, vq, ap = _grid(WP), _grid(RF), _grid(VQ), _grid(AP)
        gs = _sub(WP['P2_AN'], WP['P0_AN'])
        ga = _sub(RF['P2_AN'], RF['P0_AN'])
        gb = _sub(AP['P2_AN'], AP['P0_AN'])
        adherence, retention = RF['P1_AC'], AP['P1_AC']
        penalty = _sub(RF['P1_AA'], RF['P1_AC'])
        leakage = level['SL_color'][model]['P1_AC']
        robust = None if any(v is None for v in (adherence, retention, penalty, leakage)) else \
            0.25 * (adherence + retention + (100 - max(penalty, 0)) + (100 - leakage))
        rendering = None if any(s is None for s in S.values()) else mean(S.values())
        granularity = None if any(v is None for v in (gs, ga, gb)) else 50 + (gs + ga + gb) / 6
        overall = None if any(v is None for v in (rendering, granularity, robust)) else \
            0.50 * rendering + 0.25 * granularity + 0.25 * robust
        scores[model] = dict(preservation=wp, realization=rf, quality=vq, persistence=ap,
                             structure=gs, appearance=ga, binding=gb,
                             adherence=adherence, retention=retention, penalty=penalty, leakage=leakage,
                             rendering=rendering, granularity=granularity, robustness=robust, overall=overall)
    return scores, per_cell, families


def main():
    B.OUT.mkdir(parents=True, exist_ok=True)
    values = P.collect()
    models = B.generators(values)
    scores, per_cell, families = compute(values, models)
    ranked = sorted(models, key=lambda m: (scores[m]['overall'] is not None, scores[m]['overall'] or 0), reverse=True)
    rows = [dict(Model=m, **{k: scores[m][k] for k in FIELDS}) for m in ranked]
    B.write('composite.csv', rows)
    B.write('composite_coverage.csv', [dict(metric=k, families=v, cells='P1_AC' if k == 'SL_color' else ','.join(B.CELLS))
                                       for k, v in families.items()])
    B.write('composite_grid.csv', [dict(Model=m, cell=c, **per_cell[m][c]) for m in ranked for c in B.CELLS])
    table = [[r['Model']] + ['—' if r[k] is None else f'{r[k]:.2f}' for k in FIELDS] for r in rows]
    notes = [
        'Generated ' + datetime.now(timezone.utc).isoformat(),
        'Paper composite (arXiv 2611.16217v2, supplementary evaluation section): '
        'WP = 0.40 E + 0.40 M + 0.20 K; RF, VQ, AP and WP are averaged over the 3x3 grid; '
        'Structure/Appearance/Binding = P2 - P0 of WP/RF/AP under AN; '
        'Adherence = RF(P1,AC), Retention = AP(P1,AC), Penalty = RF(P1,AA) - RF(P1,AC), Leakage = SL(P1,AC); '
        'R = mean over cells of 100 (WP/100)^0.40 (RF/100)^0.20 (AP/100)^0.30 (VQ/100)^0.10; '
        'G = 50 + (Structure + Appearance + Binding)/6; '
        'C_rob = 0.25 [Adherence + Retention + (100 - max(Penalty, 0)) + (100 - Leakage)]; '
        'Overall = 0.50 R + 0.25 G + 0.25 C_rob.',
        'Each input uses the families that all compared models complete in the cells it needs (nine cells, or P1_AC '
        'for Leakage); missing inputs stay missing. Coverage per input: composite_coverage.csv. Per-cell detail: '
        'composite_grid.csv.',
    ]
    md = ['# Composite scores', '', *[s + '\n' for s in notes],
          '| ' + ' | '.join(HEADERS) + ' |', '| ' + ' | '.join(['---'] * len(HEADERS)) + ' |']
    md += ['| ' + ' | '.join(row) + ' |' for row in table]
    (B.OUT / 'composite.md').write_text('\n'.join(md) + '\n')
    page = '<!doctype html><meta charset="utf-8"><title>Composite scores</title><style>body{font:14px/1.6 system-ui;margin:30px}table{border-collapse:collapse}th,td{border:1px solid #ccc;padding:8px;white-space:nowrap;text-align:right}th:first-child,td:first-child{text-align:left}thead{background:#eef3f8}</style><h1>Composite scores</h1>'
    page += ''.join('<p>' + html.escape(s) + '</p>' for s in notes)
    page += '<div style="overflow:auto"><table><thead><tr>' + ''.join('<th>' + html.escape(s) + '</th>' for s in HEADERS) + '</tr></thead><tbody>'
    page += ''.join('<tr>' + ''.join('<td>' + html.escape(s) + '</td>' for s in row) + '</tr>' for row in table)
    (B.OUT / 'composite.html').write_text(page + '</tbody></table></div>')
    print(B.OUT / 'composite.html')


if __name__ == '__main__':
    main()
