
"""Frozen inputs shared by the manuscript tables, figures and numerical audit."""
import csv

import numpy as np

import data as d

SOURCE = 'b1_phase2d/metrics_phase2d.json'
frozen = d.read(SOURCE)
C1 = frozen['control1_2x2_decoupling']
C2 = frozen['control2_end_to_end_replay']
C3 = frozen['control3_missing_bias_and_3x2']
C4 = frozen['control4_fusion_and_baselines']
SDBS, VB = PANELS = ('SDBS-259', 'VB-Mols')
UPSTREAM = dict(zip(PANELS, (d.A, d.B)))
PI = '0.35'
RAW, NORM, WIN, MAX, MIX, REV = CELLS = (
    'RawRank_RawConf', 'NormRank_NormConf', 'NormRank_RawWinnerConf',
    'NormRank_RawMaxConf', 'NormRank_NormRel_RawWinnerAbs', 'RawRank_NormConf',
)
CELL_LABELS = dict(zip(CELLS, (
    'Raw rank / raw axes', 'Normalized rank / normalized axes',
    'Normalized rank / raw winner + raw entropy', 'Normalized rank / raw max + raw entropy',
    'Normalized rank / raw winner + normalized entropy', 'Raw rank / normalized axes',
)))
SIGNALS = {'norm_entropy': 'Negative normalized entropy',
           'logit_margin': 'Logit margin', 'top_logit': 'Raw winner logit'}
GATE, MIN = d.DUAL, 'Dual-MinRank (OOF)'
ENGINES = {'E2E-TriLogitSum': 'E2E-Tri', 'E2E-JointMMM': 'E2E-JointMMM',
           'E2E-IndepTri': 'E2E-IndepTri'}
ZERO, RANDOM, ONLINE, FULL = POLICIES = ('0%-IR', 'Random-30%', 'Entropy-30%', '100%-IR')
CONTRASTS = ((d.TRI, d.LOG), (d.IT, 'Indep-LogitSum'), (d.IT, d.TRI))
STACKS = ('Shared', 'Independent')


def ablation():
    return d.read('b1_phase2e/metrics_phase2e.json')


def fixed_route(panel, engine, pi=PI):
    return ablation()['E1'][panel][engine][pi]


def value(metric, avg='Micro'):
    return metric[avg]['estimate']


def percent(x, digits=2):
    return 'n/a' if x is None else f'{100*x:.{digits}f}'


def fmt(metric, avg='Micro', *, factor=100, digits=2, signed=False, ci=False):
    x = value(metric, avg)
    if x is None:
        return 'n/a'
    flag = '+' if signed else ''
    render = lambda v: f'{factor*v:{flag}z.{digits}f}'
    result = render(x)
    bounds = metric[avg]['ci95']
    if ci and all(v is not None for v in bounds):
        result += f' [{render(bounds[0])}, {render(bounds[1])}]'
    return result.replace('-', r'\ensuremath{-}')


def area(panel, cell, pi=PI, engine=d.TRI, gate=GATE):
    return C1[panel][engine]['deployments'][pi]['cells'][cell]['curves'][gate]['AURC']


def dec_delta(panel, cell, reference=NORM, pi=PI, engine=d.TRI, gate=GATE):
    return C1[panel][engine]['deployments'][pi]['paired_delta_aurc'][f'{cell} minus {reference}'][gate]


def replay(panel, engine, policy=ONLINE, pi=PI):
    return C2[panel][engine]['policies'][policy][pi]


def replay_delta(panel, engine, reference=RANDOM, pi=PI, gate=GATE):
    return C2[panel][engine]['paired_delta_aurc'][pi][f'{ONLINE} minus {reference}'][gate]


def discriminator(panel, mode, signal='top_logit', engine=d.TRI, stratum=None):
    if stratum is None:
        return C3[panel]['matrix']['full']['methods'][engine][mode]['signals'][signal]
    return C3[panel]['mechanical_strata'][engine][stratum][mode][signal]


def rankers(panel, view='full'):
    return C4[panel]['resource_table'][view]['methods']


def increments(panel, method, reference):
    return rankers(panel)[method]['incremental_delta'][reference]


def stack(panel, family):
    return C4[panel]['logistic_stacking'][family]


def fixed(panel, engine=d.J):
    return d.panel(UPSTREAM[panel])['selective_ir']['fixed_policies']['0.3'][engine]['norm_entropy']


def exposure():
    rows = d.external_rows(d.API)
    unseen = [entry for _, entry in rows if entry['sdbs_train_eval_unseen']]
    train = sum(entry['primary_nist']['split'] == 'train' for _, entry in rows)
    assert all(entry['primary_nist']['split'] == 'train' for entry in unseen)
    return len(rows), len(rows)-len(unseen), train, len(unseen)


def running_example():
    with (d.ROOT / d.SCORES).open(encoding='utf-8-sig', newline='') as handle:
        rows = sorted((r for r in csv.DictReader(handle) if r['query_id'] == 'SDBS045'),
                      key=lambda r: r['candidate_id'])
    z = np.array([[float(row[f'{k}_logit']) for row in rows] for k in ('raman','ir','joint')])
    truth, = (i for i, row in enumerate(rows) if row['is_true'] == '1')
    norm = (z-z.mean(axis=1, keepdims=True)) / z.std(axis=1, keepdims=True)
    return rows, z, truth, [int(i) for i in (*z.argmax(axis=1), z.sum(axis=0).argmax(), norm.sum(axis=0).argmax())]


def claims():
    result = {}
    def pair(key, n, total):
        result[key] = f'{n:,}/{total:,}'
    def est(key, metric, *args, **kwargs):
        result[key] = fmt(metric, *args, **kwargs)
    def signed(key, metric):
        est(key, metric, signed=True, ci=True)

    for p, tag in zip(PANELS, ('s', 'v')):
        upstream = d.panel(UPSTREAM[p])
        for key in ('queries','formulas','pairs'):
            result[f'{tag}-{key}'] = f'{upstream[key]:,}'
        clean = d.panel(UPSTREAM[p], 'clean_distractor')
        for key in ('queries','pairs'):
            result[f'{tag}-clean-{key}'] = f'{clean[key]:,}'
        c1 = C1[p][d.TRI]
        result[f'{tag}-changes'] = str(c1['intact_winner_disagreement'])
        for cell, name in ((RAW, 'raw'), (NORM, 'norm')):
            hits = c1['closed_top1'][cell]['hits']
            result[f'{tag}-{name}-hits'] = f'{hits:,}'
            pair(f'{tag}-{name}-fraction', hits, c1['queries'])
        for key, name in (('original_hit','hit'), ('original_miss','miss')):
            strata = C3[p]['mechanical_strata'][d.TRI][key]
            pair(f'{tag}-{name}-fraction', strata['n'], c1['queries'])
            for sig, short in zip(SIGNALS, ('entropy','margin','logit')):
                result[f'{tag}-{name}-{short}'] = percent(
                    discriminator(p, 'Mouth_B', sig, stratum=key)['Micro']['AUROC'])
        for engine, name in ((d.TRI,'tri'),(d.J,'joint')):
            for mode, short in (('Mouth_B','intact'),('matched_size_3A','matched')):
                m = discriminator(p, mode, engine=engine)
                est(f'{tag}-{name}-{short}-auc', m['AUROC'])
                est(f'{tag}-{name}-{short}-fpr', m['FPR@95%TPR'])
        result[f'{tag}-two'] = str(C3[p]['mechanical_strata'][d.TRI]['K=2']['n'])
        result[f'{tag}-replacement'] = str(C3[p]['constant_size_K_replacement']['extra_scored_query_candidate_pairs'])

        for eng, short in zip(ENGINES, ('tri','joint','ind')):
            signed(f'{tag}-e2e-{short}', replay_delta(p, eng))
            for rate in ('intact','removed','mixed'):
                est(f'{tag}-{short}-{rate}', replay(p, eng)[rate + '_IR_rate'])

        for (m, ref), short in zip(CONTRASTS, ('shared','ind','ensemble')):
            con = increments(p, m, ref)
            signed(f'{tag}-fusion-{short}', con['top1'])
            result[f'{tag}-fusion-{short}-hits'] = f'{con["net_hits"]:+d}'
        for family, met in zip(STACKS, (d.TRI, d.IT)):
            entry = stack(p, family)
            pair(f'{tag}-stack-{family}', entry['hits'], entry['n'])
            fit = rankers(p)[met]
            pair(f'{tag}-equal-{family}', fit['hits'], fit['n'])
        cal = C4[p]['calibration']
        for key in ('Brier','ECE_10'):
            for state, mode in (('raw','raw_sigmoid_of_pool_max'), ('cal','oof_logistic')):
                est(f'{tag}-{key}-{state}', cal[mode][key], factor=1, digits=3)
        ir = fixed(p)
        signed(f'{tag}-ir-random', ir['gain_vs_random'])
        for key in ('Raman_top1','Top1','all_IR_top1','measurement_rate'):
            est(f'{tag}-ir-{key}', ir[key])
        pair(f'{tag}-ir-measured', ir['measured'], upstream['queries'])
        result[f'{tag}-ir-net'] = f'{ir["net_correct"]:+d}'
        result[f'{tag}-ir-net-absolute'] = str(ir['net_correct'])
        est(f'{tag}-ir-recovery', ir['fraction_of_all_IR_gain'], ci=True)

    for pi, name in zip(d.PIS[1:], ('20','35','50')):
        penalty = value(area(VB,NORM,pi))-value(area(VB,RAW,pi))
        result[f'v-penalty-{name}'] = f'{100*penalty:+.2f}'
        signed(f'v-win-{name}', dec_delta(VB, WIN, pi=pi))
        signed(f'v-max-{name}', dec_delta(VB, MAX, pi=pi))
    result['v-extra-hits'] = str(C1[VB][d.TRI]['closed_top1'][NORM]['hits']-C1[VB][d.TRI]['closed_top1'][RAW]['hits'])
    result['v-raw-distance'] = f'{100*max(abs(value(dec_delta(VB, cell, RAW))) for cell in (WIN,MAX)):.3f}'
    est('v-max-vs-raw',dec_delta(VB,MAX,RAW),signed=True,ci=True,digits=3)
    est('v-reverse-point',dec_delta(VB,REV,RAW),signed=True)
    signed('v-reverse', dec_delta(VB,REV,RAW))
    e1 = fixed_route(SDBS,'E2E-TriLogitSum')['paired_delta_aurc']
    for name, contrast in (
        ('pool','Pooled-ECDF Online minus Branch-ECDF Online'),
        ('logistic','Logistic Online minus Branch-ECDF Online'),
        ('random-gate','Logistic Online minus Branch-ECDF Random'),
        ('random-logistic','Logistic Online minus Logistic Random'),
    ):
        signed('s-e1-'+name, e1[contrast])
    signed('v-ind-win', dec_delta(VB,WIN,engine=d.IT))
    signed('s-hybrid-a', dec_delta(SDBS,MIX))
    signed('s-win-min', dec_delta(SDBS,WIN,gate=MIN))

    ss = d.panel(d.A)
    sb = ss['abstention']
    panels = [sb[m] for m in (d.R,d.J,d.LOG,d.TRI,'Indep-Raman','Indep-LogitSum')]
    wins = [all(d.interval(z['paired_AURC_reduction'][g][axis],avg)[0] > 0
                for z in m['deployments'].values() for avg in d.AVGS for axis in ('norm_entropy','top_logit'))
            for m in panels for g in next(iter(m['deployments'].values()))['paired_AURC_reduction']]
    pair('s-universal', sum(wins), len(wins))
    op = C1[VB][d.TRI]['deployments'][PI]['cells'][RAW]['operating_points'][GATE]
    for n in (10,5):
        row = op[f'risk_le_{n:02}']
        for avg, mode in zip(d.AVGS, ('micro','macro')):
            pair(f'v-fold-{n}-{mode}', row['folds_met'][avg], len(row['per_fold']))
            for key in ('risk','coverage'):
                est(f'v-fold-{n}-{mode}-{key}', row[key], avg)
    ad = ss['selective_ir']['adaptive_policy']['0.3']
    est('s-oof-recovery', ad['fraction_of_all_IR_gain'])
    signed('s-oof-random', ad['gain_vs_random'])
    signed('v-ind-ir-random', fixed(VB,d.IT)['gain_vs_random'])

    q = ss['fusion']['quadrants']['MMM']
    rb = d.panel(d.B)['ranking']['quadrants'][d.R]['R1_I1']
    for p, flag, method in ((SDBS,'s',q), (VB,'v',rb)):
        for m, label in ((d.J,'joint'), (d.TRI,'tri')):
            n, hits = ((method[m]['R1_I1']['n'],method[m]['R1_I1']['correct']) if p == SDBS
                       else (method['queries'],method['methods'][m]['correct']))
            pair(f'{flag}-flips-{label}', n-hits,n)

    total, overlap, train, unseen = exposure()
    pair('api-overlap', overlap,total)
    pair('api-train', train,total)
    result['api-unseen'] = str(unseen)
    result['api-n'] = str(total)
    sd = C1[d.API]
    losses = len(sd['raw_hit_to_norm_miss'])
    pair('api-sd', sd['joint_smallest_sd_in_loss_cases'], losses)
    pair('api-nojoint', sd['remove_normalized_joint_restores_truth_in_loss_cases'], losses)
    ext = d.read(d.C)['panels']
    for domain, tag in ((d.API,'api'),(d.ETH,'eth')):
        block = ext[domain]['all']
        result[f'{tag}-n'] = str(block['n'])
        for m, label in ((d.R,'raman'),(d.I,'ir'),(d.J,'joint'),(d.TRI,'tri'),(d.NORM,'norm')):
            hits = block['methods'][m]['top1_count']
            pair(f'{tag}-{label}-hits', hits,block['n'])
    for m, name in ((d.J,'joint'),(d.TRI,'tri')):
        eth = ext[d.ETH]['rejection'][m]['top_logit']
        result[f'eth-{name}-ks'] = f'{eth["present_domain_KS_D"]:.3f}'
        result[f'eth-{name}-auc'] = f'{eth["missing_AUROC"]:.3f}'
    rows, z, truth, winners = running_example()
    result['running-pool'] = str(len(rows))
    score = z.sum(axis=0)
    result['running-tri-margin'] = f'{score[truth]-score[winners[2]]:+.2f}'
    assert winners[0] == winners[1] == winners[3] == truth and winners[2] != truth
    boot = frozen['bootstrap']
    result['bootstrap-seed'] = str(boot['seed'])
    for p, tag in zip(PANELS, ('s','v')):
        result[f'{tag}-bootstrap'] = f'{boot[p]:,}'
    return result


def claim_tex():
    return '\n'.join(
        [r'\newcommand{\Result}[1]{\csname result:#1\endcsname}'] +
        [rf'\expandafter\def\csname result:{k}\endcsname{{{v}}}' for k, v in claims().items()]
    )+'\n'
