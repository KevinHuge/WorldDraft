"""The reader-facing report: world-preserving rendering, draft support and source-target disentanglement."""
import csv
import html
from datetime import datetime, timezone
from statistics import mean

from worlddraft_eval.report import tables as B, results as P, composite

OUT = B.BASE
MODELS = []  # generators in the aggregated results; set in main()
GROUPS = [
    ('Entity & Spatial Fidelity / Motion & Event Fidelity', B.ENTITY_METRICS + B.MOTION_METRICS),
    ('Camera Fidelity', B.CAMERA_METRICS),
    ('Rendering Instruction Fidelity', B.RF),
    ('Appearance Persistence', B.AP),
]
LABELS = dict(B.LABELS)
for prefix in ('RF', 'AP'):
    for attr in ('color', 'material', 'texture', 'environment', 'lighting'):
        LABELS[f'{prefix}_{attr}'] = f'{prefix} {attr}↑'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    values = P.collect()
    MODELS[:] = B.generators(values)
    md = []
    page = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>WorldDraft results</title>',
            '<style>body{font:15px/1.7 system-ui,sans-serif;max-width:1550px;margin:30px auto;padding:0 20px;color:#20252b}h1,h2,h3{line-height:1.35}h2{margin-top:42px;border-bottom:2px solid #d9e2ee;padding-bottom:10px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:13px;margin:12px 0}td,th{border:1px solid #dce1e7;padding:7px 10px;text-align:right;white-space:nowrap}td:first-child,th:first-child{text-align:left}thead{background:#eef3f8}tbody tr:nth-child(even){background:#fafbfc}.scroll{overflow:auto}details{margin:15px 0;border:1px solid #dce1e7;padding:12px}summary{cursor:pointer;font-weight:600}a{color:#24579c}p{max-width:1200px}nav{padding:14px;background:#eef3f8}@media print{details{break-inside:avoid}body{max-width:none}}</style>']

    def heading(text, level=2, anchor=None):
        md.extend(['#' * level + ' ' + text, ''])
        attr = f' id="{anchor}"' if anchor else ''
        page.append(f'<h{level}{attr}>{html.escape(text)}</h{level}>')

    def paragraph(text):
        md.extend([text, ''])
        page.append('<p>' + html.escape(text) + '</p>')

    def table(headers, rows):
        assert all(len(row) == len(headers) for row in rows)
        md.extend(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'])
        md.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)
        md.append('')
        page.append('<div class="scroll"><table><thead><tr>' + ''.join('<th scope="col">' + html.escape(x) + '</th>' for x in headers) + '</tr></thead><tbody>')
        for row in rows:
            page.append('<tr>' + ''.join('<td>' + html.escape(str(x)) + '</td>' for x in row) + '</tr>')
        page.append('</tbody></table></div>')

    def begin(title):
        md.extend(['<details>', '<summary>' + title + '</summary>', ''])
        page.append('<details><summary>' + html.escape(title) + '</summary>')

    def end():
        md.extend(['</details>', ''])
        page.append('</details>')

    def cases(metric, cells):
        return B.cohort(values, MODELS, metric, cells)

    def score(model, metric, cells, cohort):
        if not cohort:
            return None
        return mean(mean(values[model, case, cell, metric] for cell in cells) for case in cohort) * B.scale(metric)

    def fmt(value):
        return '—' if value is None else f'{value:.2f}'

    def absolute(metrics, cells, models=MODELS):
        cohorts = {metric: cases(metric, cells) for metric in metrics}
        headers = ['Model'] + [f'{LABELS.get(k,k)} (n={len(cohorts[k])})' for k in metrics]
        rows = []
        for model in models:
            row = [model]
            for metric in metrics:
                cohort = cohorts[metric]
                available = all((model, c, cell, metric) in values for c in cohort for cell in cells)
                row.append(fmt(score(model, metric, cells, cohort)) if available else 'N/A')
            rows.append(row)
        table(headers, rows)

    heading('WorldDraft results', 1)
    paragraph('Generated ' + datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC') + '. Metric definitions: eval/docs/metrics.md.')
    page.append('<nav><a href="#rendering">I. World-Preserving Rendering</a> · <a href="#draft-support">II. Draft Support</a> · <a href="#disentanglement">III. Source–Target Disentanglement</a> · <a href="#composite">IV. Composite scores</a> · <a href="#appendix">Reference and full grid</a></nav>')
    paragraph(f'The main tables compare {len(MODELS)} generators, 48 families × 9 cells = 432 videos each; the draft is listed in the appendix. Each video is scored, cells are averaged within a family, then families are averaged equally. n is the number of families that every compared generator completes for that metric; all models in a table use the same families.')
    paragraph('Proportions are shown in 0–100 and differences in percentage points; CLIP is cosine ×100; ViPE Rot is in degrees, Trans and CamMC are unitless. ↑ higher is better, ↓ lower is better. — means undefined or no result; N/A means not applicable or not comparable on the shared families. The paper composite scores are in section IV.')
    paragraph('Invalid Timing answers are re-asked twice; remaining errors stay in the coverage denominator. The full-grid table of all generators is also in tables/all_models.csv.')
    heading('I. World-Preserving Rendering', anchor='rendering')
    for title, cells in [('1. Canonical operating point: P1 × AN', ['P1_AN']), ('2. Full grid: mean over the 3×3 cells', B.CELLS)]:
        heading(title, 3)
        for group, metrics in GROUPS:
            paragraph(group)
            absolute(metrics, cells)
        begin('Image quality, aesthetic quality and CLIP alignment')
        absolute(B.QUALITY, cells)
        end()
    paragraph('The canonical point uses one video per family, the full grid nine. Camera covers D01–D08 only (72 videos per generator); the draft P2_AA reference compared with itself is excluded.')

    heading('II. Draft Support', anchor='draft-support')
    paragraph('Alignment fixed, P0 → P1 → P2. Each cell shows P0 / P1 / P2 with (Δ01 / Δ12) in brackets, on the families complete for all three polish levels (n families, 3n videos per model). For lower-is-better errors a negative difference is an improvement.')
    for a in ('AN', 'AA', 'AC'):
        begin('Alignment = ' + a + ': low-polish fidelity and polish benefit')
        cells = [f'P{p}_{a}' for p in range(3)]
        for group, metrics in GROUPS:
            paragraph(group)
            cohorts = {k: cases(k, cells) for k in metrics}
            rows = []
            for model in MODELS:
                row = [model]
                for k in metrics:
                    v = [score(model, k, [c], cohorts[k]) for c in cells]
                    row.append('—' if not cohorts[k] else ' / '.join(map(fmt, v)) + f' ({v[1]-v[0]:+.2f} / {v[2]-v[1]:+.2f})')
                rows.append(row)
            table(['Model'] + [f'{LABELS.get(k,k)} (n={len(cohorts[k])})' for k in metrics], rows)
        end()

    heading('III. Source–Target Disentanglement', anchor='disentanglement')
    paragraph('Polish fixed, AN / AA / AC. Each cell shows AN / AA / AC with (AA − AC) in brackets: the conflict penalty for RF, the change of world preservation under conflict for the other metrics. n is the number of families complete for all three alignments.')
    for p in range(3):
        begin(f'Polish = P{p}: target compliance, conflict penalty and world stability')
        cells = [f'P{p}_{a}' for a in ('AN', 'AA', 'AC')]
        for group, metrics in [('Target Compliance under Conflict / RF', B.RF)] + GROUPS[:2] + [('Appearance Persistence under Conflict', B.AP)]:
            paragraph(group)
            cohorts = {k: cases(k, cells) for k in metrics}
            rows = []
            for model in MODELS:
                row = [model]
                for k in metrics:
                    v = [score(model, k, [c], cohorts[k]) for c in cells]
                    row.append('—' if not cohorts[k] else ' / '.join(map(fmt, v)) + f' ({v[1]-v[2]:+.2f})')
                rows.append(row)
            table(['Model'] + [f'{LABELS.get(k,k)} (n={len(cohorts[k])})' for k in metrics], rows)
        end()
    heading('Source appearance leakage: color ↓', 3)
    cells = [f'P{p}_AC' for p in range(3)]
    cohort = cases('SL_color', cells)
    table(['Model', 'P0 AC', 'P1 AC', 'P2 AC', 'Mean', 'Families'], [[m] + [fmt(score(m, 'SL_color', [c], cohort)) for c in cells] + [fmt(score(m, 'SL_color', cells, cohort)), len(cohort)] for m in MODELS])
    paragraph('Explicit source–target color conflicts only: the share of answers that still see the source color (lower is better), on families complete for the three AC cells. Material and texture leakage are not measured.')
    heading('Conflict penalty across polish levels: common conflict colors', 3)
    common_path = B.OUT / 'common_color_conflict.csv'
    with common_path.open(encoding='utf-8-sig') as f:
        common = {r['Model']: r for r in csv.DictReader(f)}
    keys = ['CP_P0', 'CP_P1', 'CP_P2', 'deltaCP_01', 'deltaCP_12']
    table(['Model', 'CP P0', 'CP P1', 'CP P2', 'ΔCP01', 'ΔCP12', 'Families'], [[m] + [fmt(float(common[m][k])) for k in keys] + [common[m]['families']] for m in MODELS])
    paragraph('Computed on the same color questions in every polish level: colors that conflict explicitly in P0, P1 and P2, observable in all six AA/AC cells and validly answered for every compared generator and the draft. It is not a difference of RF_total over different attribute sets, and differs from the all-attribute conflict penalty above.')

    heading('IV. Composite scores', anchor='composite')
    paragraph('Paper composite (arXiv 2611.16217v2, supplementary evaluation section). Preservation WP = 0.40 E + 0.40 M + 0.20 K with E = 0.25 GC + 0.25 LC + 0.50 BI, M = 0.25 TC + 0.50 ISR + 0.25 EC and K = 100[1 − ½(Rot/180 + Trans/2)]; Realization RF = RF_total, Quality VQ = ½(IQ + Aesthetic), Persistence AP = AP_total. WP, RF, VQ and AP average the nine cells. Structure / Appearance / Binding are the P2 − P0 changes of WP / RF / AP under AN. Adherence = RF(P1, AC), Retention = AP(P1, AC), Penalty = RF(P1, AA) − RF(P1, AC), Leakage = SL(P1, AC). The Overall score combines Rendering R (mean over cells of 100 (WP/100)^0.40 (RF/100)^0.20 (AP/100)^0.30 (VQ/100)^0.10), Granularity G = 50 + (Structure + Appearance + Binding)/6 and Conflict Robustness C_rob = ¼[Adherence + Retention + (100 − max(Penalty, 0)) + (100 − Leakage)] as 0.50 R + 0.25 G + 0.25 C_rob.')
    scores, _, _ = composite.compute(values, MODELS)
    ranked = sorted(MODELS, key=lambda m: (scores[m]['overall'] is not None, scores[m]['overall'] or 0), reverse=True)
    keys = ['preservation', 'realization', 'quality', 'persistence', 'structure', 'appearance', 'binding',
            'adherence', 'retention', 'penalty', 'leakage', 'overall']
    table(['Model', 'Preservation (WP)', 'Realization (RF)', 'Quality (VQ)', 'Persistence (AP)', 'Structure',
           'Appearance', 'Binding', 'Adherence', 'Retention', 'Penalty', 'Leakage', 'Overall'],
          [[m] + [fmt(scores[m][k]) for k in keys] for m in ranked])
    paragraph('Each input uses the families that all generators complete in the cells it needs: the nine cells for WP, RF, VQ and AP, P1_AC for Leakage. Missing inputs stay missing. Per-input family counts: tables/composite_coverage.csv; per-cell E, M, K, WP, RF, VQ, AP and S: tables/composite_grid.csv; R, G and C_rob: tables/composite.csv.')

    heading('Appendix: draft reference, full grid and scope', anchor='appendix')
    begin('Draft reference: canonical P1 AN (not ranked)')
    for group, metrics in GROUPS:
        paragraph(group)
        absolute(metrics, ['P1_AN'], ['draft'])
    paragraph('Tracking of the draft uses a stronger SAM 2 fallback than for generators, so it is not an upper bound under the same detection protocol.')
    end()
    begin('Full 3×3 grid: every metric per cell')
    for k in B.METRICS:
        cells = [c for c in B.CELLS if k != 'SL_color' or c.endswith('AC')]
        cohort = cases(k, cells)
        paragraph(LABELS.get(k, k) + f'; shared families n={len(cohort)}')
        table(['Model'] + cells, [[m] + [fmt(score(m, k, [c], cohort)) for c in cells] for m in MODELS])
    end()
    paragraph('Scope: global Count requires all three sampled instants to be correct. BBox IoU compares amodal projected GT boxes with tracked boxes, with a GT-box-initialized SAM 2 fallback when detection finds no instance. Track coverage measures temporal coverage rather than path accuracy; Timing Coverage counts localized events without thresholding the timing error; camera errors are measured against the ViPE estimate of the draft; AP requires a correct anchor. Image quality, aesthetic quality and CLIP alignment are reported separately from RF.')
    paragraph('Source: the per-video scores (per_video.csv) of the aggregated result directories.')
    page.append('</html>')
    (OUT / 'result.md').write_text('\n'.join(md))
    (OUT / 'result.html').write_text('\n'.join(page))

    # The common-camera cohort must cover the 8 D-series families.
    for k in B.CAMERA_METRICS:
        assert len(cases(k, B.CELLS)) == 8
        assert all(score(m, k, B.CELLS, cases(k, B.CELLS)) is not None for m in MODELS)
    for k in B.ENTITY_METRICS + ['RF_total', 'AP_total']:
        assert len(cases(k, B.CELLS)) == 48, k
    # The report must agree with canonical_P1_AN.csv.
    with (B.OUT / 'canonical_P1_AN.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['Model'] not in MODELS:
                continue
            for k in B.DF + B.RF + B.AP + B.QUALITY:
                cohort = cases(k, ['P1_AN'])
                assert abs(float(r[k]) - score(r['Model'], k, ['P1_AN'], cohort)) < 1e-8, (r['Model'], k)
    assert page.count('</details>') == sum(x.startswith('<details>') for x in page)
    print(f'Report for {len(MODELS)} generators checked against the canonical table: {OUT}')


if __name__ == '__main__':
    main()
