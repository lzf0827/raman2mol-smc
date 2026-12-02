"""Vector framework and frozen SDBS examples for Fig. 1a."""
import csv
import os
import pickle
from collections import defaultdict
from pathlib import Path

import lmdb
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from rdkit import Chem
from rdkit.Chem import rdDepictor
from scipy.special import softmax, xlogy

import data as d

NAVY, BLUE, AMBER, GREEN, RED, SLATE = '#1E3A5F', '#2563EB', '#D97706', '#059669', '#B91C1C', '#64748B'
MUTED, OCHRE, TEAL = '#475569', '#9A4A00', '#0F766E'
EXAMPLE, BYPASS = 'SDBS020', 'SDBSTEST176'


def frozen_examples():
    groups = defaultdict(list)
    with (d.ROOT / d.SCORES).open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            groups[row['query_id']].append(row)
    assignments = d.panel(d.A)['fold_assignment']
    pool = sorted(groups[EXAMPLE], key=lambda row: row['candidate_id'])
    panel_rows = {row['structure_id']: row for row in d.read(d.PANEL)['candidates']}
    example = next(row for row in pool if row['is_true'] == '1')
    path = Path(os.environ['PAPER_SDBS_LMDB'])
    digest = d.sha(path)
    if digest != d.read('gate0/provenance_pubchem50.json')['test_lmdb_sha256']:
        raise ValueError('SDBS example LMDB SHA-256 disagrees with frozen Gate-0 source')
    key = example['query_lmdb_key']
    with lmdb.open(str(path), subdir=False, readonly=True, lock=False, readahead=False) as db:
        with db.begin() as txn:
            record = pickle.loads(txn.get(key.encode('ascii')))
    traces = {mode: np.asarray(record[mode], dtype=float) for mode in ('raman', 'ir')}
    assert all(trace.shape == (1024,) for trace in traces.values())
    spectrum_audit = {'name': path.name, 'sha256': digest, 'query_id': EXAMPLE, 'lmdb_key': key,
                      'points': {mode: len(trace) for mode, trace in traces.items()},
                      'nominal_grid_cm_inverse': [400, 4000]}

    truth = [row['is_true'] == '1' for row in pool]
    raw = np.array([[float(row[f'{mode}_logit']) for row in pool] for mode in ('raman', 'ir', 'joint')])
    picks = np.argsort(-raw[0], kind='stable')[:3]
    assert len(pool) == 50 and truth[picks[2]] and truth[raw.sum(axis=0).argmax()]
    candidates = [panel_rows[pool[i]['candidate_id']] for i in picks]
    assert all(row['formula'] == example['formula'] for row in candidates)
    raman = {q: softmax([float(row['raman_logit']) for row in rows]) for q, rows in groups.items()}
    order = sorted((q['query_id'] for q in assignments), key=lambda q: xlogy(raman[q], raman[q]).sum()
                   / np.log(len(raman[q])))
    measured = d.panel(d.A)['selective_ir']['fixed_policies']['0.3'][d.J]['norm_entropy']['measured']
    assert EXAMPLE in order[:measured] and BYPASS in order[measured:]
    bypass = np.sort(raman[BYPASS])[-3:][::-1]
    acquire = softmax(raw[0])[picks]
    fusion_audit = {'formula': example['formula'], 'pool_size': len(pool), 'lower_bar_bounds': [-25, -75],
                    'bypass_query': BYPASS, 'bypass_softmax': bypass.tolist(),
                    'candidates': [{'pool_index': int(i) + 1, 'candidate_id': row['structure_id'],
                                    'smiles': row['candidate_kekule_smiles'], 'is_true': truth[i],
                                    'logits_R_I_J_Tri': [*raw[:, i].tolist(), float(raw[:, i].sum())],
                                    'raman_softmax': float(p)}
                                   for i, row, p in zip(picks, candidates, acquire)]}
    return traces, raw[:, picks], acquire, bypass, groups, spectrum_audit, fusion_audit


def decision_plane(groups):
    """Replay one frozen SDBS held-out fold in the gate's native percentile coordinates."""
    panel = d.panel(d.A)
    pi, fold, operating_point = '0.2', 3, 'risk_le_10'
    deploy = panel['abstention'][d.TRI]['deployments'][pi]
    record = next(row for row in deploy['oof'] if row['fold'] == fold)
    cut = np.array(record['rectangle'][operating_point]['threshold'])
    assignments = panel['fold_assignment']
    states = [[], []]
    hit = []
    for q in assignments:
        candidates = sorted(groups[q['query_id']], key=lambda row: row['candidate_id'])
        z = np.array([sum(float(row[k]) for k in ('raman_logit', 'ir_logit', 'joint_logit'))
                      for row in candidates])
        truth = np.array([row['is_true'] == '1' for row in candidates])
        hit.append(bool(truth[z.argmax()]))
        for state, values in zip(states, (z, z[~truth])):
            p = softmax(values)
            state.append([values.max(), min(xlogy(p, p).sum() / np.log(len(values)), 0)])
    values = np.vstack(states)
    n = len(assignments)
    mass = np.repeat([1 - float(pi), float(pi)], n)
    test = np.tile([q['fold'] == fold for q in assignments], 2)
    points = []
    for axis in values.T:
        train = axis[~test]
        order = np.argsort(train, kind='stable')
        cumulative = np.r_[0, mass[~test][order].cumsum()]
        points.append(cumulative[np.searchsorted(train[order], axis, side='right')] / cumulative[-1])
    held_out = np.flatnonzero(test[:n])
    assert len(held_out) == record['test_queries']
    sample = held_out[np.linspace(0, len(held_out) - 1, 42, dtype=int)]
    xy = np.column_stack(points)[:, ::-1]
    correct = np.array(hit)[sample]
    audit = {'method': d.TRI, 'view': 'full', 'synthetic_missing_fraction': float(pi), 'fold': fold,
             'operating_point': operating_point, 'train_percentile_thresholds_abs_rel': cut.tolist(),
             'query_ids': [assignments[i]['query_id'] for i in sample],
             'raw_axes_rel_abs_present': values[sample, ::-1].tolist(),
             'raw_axes_rel_abs_truth_removed': values[sample + n, ::-1].tolist(),
             'points': {'correct': int(correct.sum()), 'error': int((~correct).sum()), 'missing': len(sample)}}
    return xy[sample], xy[sample + n], correct, cut[::-1], audit


def draw_structure(ax, smiles, x, y):
    mol = Chem.MolFromSmiles(smiles)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    rdDepictor.Compute2DCoords(mol, canonOrient=True)
    xy = mol.GetConformer().GetPositions()[:, :2]
    extent = np.ptp(xy, axis=0)
    xy = (xy - (xy.max(axis=0) + xy.min(axis=0)) / 2) * min(1.65, 14 / extent[0], 5.35 / extent[1])
    xy += [x, y]
    atoms = [atom.GetSymbol() for atom in mol.GetAtoms()]
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        a, b = xy[[i, j]]
        unit = (b - a) / np.linalg.norm(b - a)
        normal = .21 * np.array([-unit[1], unit[0]])
        a += .88 * unit * (atoms[i] != 'C')
        b -= .88 * unit * (atoms[j] != 'C')
        for offset in (-1, 1) if bond.GetBondType() == Chem.BondType.DOUBLE else (0,):
            line = np.array([a, b]) + offset * normal
            ax.plot(*line.T, color=NAVY, lw=.68, solid_capstyle='round', zorder=4)
    for atom, (xx, yy) in zip(mol.GetAtoms(), xy):
        if atom.GetSymbol() != 'C':
            symbol = atom.GetSymbol() + 'H' * atom.GetTotalNumHs()
            ax.text(xx, yy, symbol, ha='center', va='center', fontsize=6.8, color=TEAL, zorder=5,
                    bbox=dict(boxstyle='square,pad=0', fc='white', ec='none'))


def draw_framework(fig, rate):
    traces, raw, acquire, bypass, groups, spec_audit, fusion_audit = frozen_examples()
    present, missing, correct, (xcut, ycut), gate_audit = decision_plane(groups)
    ax = fig.add_axes([4.5/171, 62.7/138, 162/171, 67/138], xlim=(0, 162), ylim=(0, 67))
    ax.set_axis_off()

    def label(x, y, text, color=NAVY, **style):
        ax.text(x, y, text, ha=style.pop('ha', 'center'), va='center', color=color,
                fontsize=style.pop('fontsize', 7), zorder=8, **style)

    def rounded(x, y, w, h, fill, radius=1.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={radius}',
                                    fc=fill, ec='none', zorder=1))

    def arrow(points, color=SLATE):
        if len(points) > 2:
            ax.plot(*np.array(points[:-1]).T, lw=.9, color=color, solid_capstyle='round', zorder=3)
        ax.add_patch(FancyArrowPatch(*points[-2:], arrowstyle='-|>', mutation_scale=7,
                                    shrinkA=0, shrinkB=0, lw=.9, color=color, zorder=3))

    def trace(mode, x, y, w, h, color):
        a = traces[mode]
        grid = np.linspace(400, 4000, len(a))
        xx, yy = x + w * (grid - 400) / 3600, y + h * (a - a.min()) / np.ptp(a)
        ax.fill_between(xx, y, yy, color=color, alpha=.16, zorder=2)
        ax.plot(xx, yy, color=color, lw=.68, zorder=4)
        label(x + w/2, y - 2.7, r'400–4000 cm$^{-1}$', MUTED, fontsize=6.8)

    def scores(x, y, w, values, color, lower, winner=False):
        yy = y + np.array([1.9, 0, -1.9])
        width = w * (values - lower) / -lower
        ax.barh(yy, [w]*3, height=1.23, left=x, color='#E2E8F0', zorder=2)
        ax.barh(yy, width, height=1.23, left=x, color=color, alpha=.84, zorder=4)
        if winner:
            ax.scatter(x + width[-1] + 1.25, yy[-1], marker='*', c='#B77906', s=25,
                       linewidths=0, zorder=6)

    def peaks(x, y, values, color):
        ax.hlines(y, x-.9, x+9.1, lw=.48, color=SLATE, zorder=4)
        ax.bar(x + np.arange(3)*3.9, values*6.4, width=1.4, bottom=y, color=color, zorder=4)

    for x, w, fill, pill, title in (
        (0, 28.5, '#F6F9FD', '#E7EFF9', '1  Inputs'),
        (31, 31.5, '#F4F8FC', '#E3EDF8', '2  Frozen Scoring'),
        (65, 46.5, '#FDF9F2', '#FAEDD7', '3  Selective IR & Tri-Path Fusion'),
        (114, 48, '#F3F9F7', '#E1F1EB', '4  Dual-Axis Gate'),
    ):
        rounded(x, 0, w, 66.2, fill, 2.25)
        rounded(x+1.15, 60.65, w-2.3, 4.5, pill, 2.15)
        label(x+w/2, 62.9, title, fontsize=6.8, weight='bold')

    label(14.25, 56.6, 'Raman', BLUE, weight='bold')
    trace('raman', 2.7, 46.7, 23.1, 7.9, BLUE)
    label(14.25, 38.8, r'Formula $F$ → Pool $\mathcal{C}(F)$', fontsize=6.8)
    for y, candidate in zip((32, 22.2, 12.4), fusion_audit['candidates']):
        rounded(2.1, y-4.23, 24.3, 8.46, '#E6EDF5', 1.25)
        rounded(2.1, y-4.05, 24.3, 8.1, 'white', 1.25)
        label(3.6, y, f'$c_{{{candidate["pool_index"]}}}$', MUTED, ha='left')
        draw_structure(ax, candidate['smiles'], 17.3, y)
    label(14.25, 4.1, '… 50 candidates', MUTED)

    arrow([(26, 50.8), (33.4, 50.8)], BLUE)
    arrow([(26.4, 32), (29.7, 32), (29.7, 47.7), (33.4, 47.7)])
    ax.add_patch(Polygon([(33.4, 45.8), (33.4, 56.7), (58.7, 55.6), (58.7, 46.9)],
                         closed=True, joinstyle='round', fc=NAVY, ec=NAVY, lw=1.1, zorder=4))
    ax.vlines([56.9, 57.6, 58.3], 47.1, 55.1, lw=.55, color='#476482', zorder=5)
    ax.add_patch(FancyBboxPatch((35, 47.7), 2, 1.55, boxstyle='round,pad=.03,rounding_size=.3',
                                fc='white', ec='none', zorder=6))
    ax.plot([35.45, 35.45, 35.65, 36.35, 36.55, 36.55], [49.26, 50.03, 50.28, 50.28, 50.03, 49.26],
            color='white', lw=.65, zorder=6)
    label(45.6, 53.0, 'Frozen Vib2Mol', 'white', fontsize=6.8, weight='bold')
    label(47.35, 48.6, 'Zero retraining', '#E0EBF8', fontsize=6.8)
    arrow([(46.75, 45.7), (46.75, 43.0)])
    label(38, 39.6, '$z_R$', BLUE, weight='bold')
    scores(41, 39.6, 13, raw[0], BLUE, -25)
    arrow([(46.75, 37), (46.75, 35.3)])
    ax.add_patch(Polygon([(39.8, 30.7), (46.75, 35.4), (54, 30.7), (46.75, 26)],
                         closed=True, fc='white', ec=NAVY, lw=.86, zorder=5))
    label(46.75, 30.7, r'$-H_{\mathrm{norm}}$', fontsize=6.9, weight='bold')
    arrow([(54, 30.7), (59.6, 30.7), (59.6, 52.9), (131.0, 52.9), (131.0, 51.25)], GREEN)
    label(78.7, 57.25, f'Low H ({100-rate:.2f}%)', TEAL, weight='bold')
    peaks(94.1, 53.9, bypass, GREEN)
    arrow([(46.75, 26), (46.75, 22.6), (64.05, 22.6), (64.05, 45.1), (70.4, 45.1)], AMBER)
    label(46.75, 17.1, f'High H ({rate:.2f}%)', OCHRE, weight='bold')
    peaks(42.85, 8.9, acquire, AMBER)

    label(89.5, 48.9, '+ Acquire IR', OCHRE, weight='bold')
    trace('ir', 72, 38.2, 35, 8.15, AMBER)
    arrow([(89.5, 33.8), (89.5, 30.65)], AMBER)
    label(70.8, 31.7, 'TriLogitSum', fontsize=6.8, weight='bold', ha='left')
    for y, mode, color, values in zip((26.8, 19.45, 12.1), ('R', 'I', 'J'), (BLUE, AMBER, RED), raw):
        label(72.4, y, f'$z_{mode}$', OCHRE if mode == 'I' else color, weight='bold')
        scores(76.5, y, 11.3, values, color, -25)
        end = {'R': (93.1, 21.05), 'I': (92.48, 19.45), 'J': (93.1, 17.85)}[mode]
        arrow([(88.45, y), (90.85, y), (90.85, end[1]), end] if mode != 'I' else [(88.45, y), end], color)
    ax.add_patch(Circle((94.8, 19.45), 2.32, fc='white', ec=NAVY, lw=.85, zorder=5))
    label(94.8, 19.45, '+', fontsize=10, weight='bold')
    label(97.7, 12.8, 'Raw sum', fontsize=6.8)
    scores(99.1, 19.45, 10.7, raw.sum(axis=0), NAVY, -75, winner=True)
    arrow([(97.2, 19.45), (98.85, 19.45)], NAVY)
    label(104.55, 24.3, r'$c^*$  Top-1', TEAL, fontsize=6.8, weight='bold')
    label(88.25, 4.4, r'$z_{\mathrm{Tri}} = z_R + z_I + z_J$', fontsize=8)
    arrow([(110.25, 19.45), (129.05, 19.45), (129.05, 23.65)], NAVY)

    plane = ax.inset_axes([125, 23.9, 34.8, 27.2], transform=ax.transData, zorder=6)
    plane.set(xlim=(0, 1), ylim=(0, 1), xticks=(0, .5, 1), yticks=(0, .5, 1))
    plane.set_xticklabels(('0', '50', '100'))
    plane.set_yticklabels(('0', '50', '100'))
    plane.tick_params(length=2, pad=1.15, labelsize=6.8, colors=MUTED)
    plane.add_patch(Rectangle((xcut, ycut), 1-xcut, 1-ycut, fc='#DBF3E8', ec='none'))
    plane.plot([xcut, xcut, 1], [1, ycut, ycut], ls=(0, (3, 2)), lw=.78, color=NAVY, zorder=5)
    plane.scatter(*present[correct].T, s=8, c=GREEN, alpha=.54, linewidths=0, clip_on=False, zorder=4)
    plane.scatter(*present[~correct].T, s=8, c=SLATE, alpha=.63, linewidths=0, clip_on=False, zorder=4)
    plane.scatter(*missing.T, s=8, c=RED, alpha=.49, marker='x', linewidths=.56, clip_on=False, zorder=4)
    for x, y, text, color, fill in (
        (.235, .90, 'Abstain', MUTED, '#F4F7FA'),
        (.765, .90, 'Accept Top-1', TEAL, '#DBF3E8'),
        (.625, .106, 'Abstain / Review', RED, '#FFF3F1'),
    ):
        plane.text(x, y, text, ha='center', va='center', color=color, weight='bold', fontsize=6.8, zorder=7,
                   bbox=dict(boxstyle='round,pad=.23,rounding_size=.55', fc=fill, ec='none', alpha=.95))
    label(116.7, 38.1, 'Absolute (top logit)', rotation=90)
    label(142.4, 16.9, r'Relative ($-H_{\mathrm{norm}}$)')
    label(142.4, 12.6, 'OOF training percentiles', MUTED, fontsize=6.8)
    for x, mark, color, text in ((116.6, 'o', GREEN, 'Correct'), (129.8, 'o', SLATE, 'Error'),
                                 (140.1, 'x', RED, 'Truth removed')):
        ax.scatter(x, 4.7, s=10, marker=mark, color=color, linewidths=.7 if mark == 'x' else 0, zorder=4)
        label(x+1.6, 4.7, text, MUTED, ha='left', fontsize=6.8)

    fig.text(.026, .433, 'Schematic pipeline: selective IR, tri-path fusion, and OOF dual-axis gates are evaluated in separate controlled replays.',
             color=MUTED, fontsize=6.8)
    return {'spectra': spec_audit, 'fusion_example': fusion_audit, 'decision_plane': gate_audit}
