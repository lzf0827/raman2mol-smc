
"""Generate the main booktabs floats and supplementary control tables."""
import re
import data as d
import make_tables as old
from revision_data import *

T = old.tex
TAB = old.tab
FLOAT = old.float_table
OUT = d.PAPER / 'tables'
AVG_LABELS = ('Micro', 'Macro')
CLOSED, INTACT, MATCHED = 'closed_set_error_ranking', 'Mouth_B', 'matched_size_3A'
ROC = ('AUROC', 'FPR@95%TPR')
TITLES = dict(zip(POLICIES, ('0% IR','Random 30%','Online entropy','100% IR')))
GATES = (MIN, 'Dual-Linear (OOF)', GATE)
SIGNAL_SHORT = dict(zip(SIGNALS, ('Entropy','Margin','Top logit')))
CELL_SHORT = dict(zip(CELLS, ('Raw / raw','Norm. / norm.','Norm. / raw winner',
                             'Norm. / raw max','Norm. / hybrid','Raw / norm.')))
PROVENANCE = 'b1_phase2d/provenance_phase2d.json'


def formatted_row(row):
    return ' & '.join(map(str, row)) + r' \\'


def table_sections(columns, sections):
    lines = []
    for title, rows in sections:
        lines += [r'\addlinespace[3pt]', rf'\multicolumn{{{columns}}}{{@{{}}l}}{{\textbf{{{title}}}}} \\']
        lines.extend(map(formatted_row, rows))
    return lines


def main_float(title, label, spec, headers, sections, note):
    body = TAB(spec, headers, []).replace(r'\bottomrule',
             '\n'.join(table_sections(len(headers), sections))+'\n'+r'\bottomrule')
    return FLOAT(title, label, body, note)


def longtable(title, label, spec, headers, rows):
    width = len(headers)
    return '\n'.join([
        r'\begingroup\scriptsize\setlength{\tabcolsep}{2pt}\setlength{\LTpre}{5pt}\setlength{\LTpost}{8pt}',
        r'\begin{longtable}{@{\extracolsep{\fill}}' + spec + r'@{}}',
        rf'\caption{{{title}}}\label{{{label}}}\\',
        r'\toprule', formatted_row(headers), r'\midrule\endfirsthead',
        rf'\multicolumn{{{width}}}{{l}}{{\tablename~\thetable\ (continued)}}\\',
        r'\toprule', formatted_row(headers), r'\midrule\endhead',
        r'\midrule\endfoot', r'\bottomrule\endlastfoot',
        *map(formatted_row, rows), r'\end{longtable}\endgroup', '',
    ])


def top1(row):
    return [fmt(row['top1']),fmt(row['top1'],'Formula-Macro'),f'{row["hits"]:,}/{row["n"]:,}']


def ranking():
    resources = (d.R,d.I,d.J,d.LOG,d.TRI,d.NORM,'Indep-LogitSum',d.IT)
    rows = []
    for meth in resources:
        s,v = (rankers(p)[meth] for p in PANELS)
        rows.append([T(meth),s['checkpoints'],s['passes_per_candidate'],*top1(s),*top1(v)])
    for family, meth in zip(STACKS,(d.TRI,d.IT)):
        resource = rankers(SDBS)[meth]
        rows.append([f'OOF L2 stack ({family.lower()})',resource['checkpoints'],
                     resource['passes_per_candidate'],*top1(stack(SDBS,family)),*top1(stack(VB,family))])
    body = TAB('lrrrrrrrr', ['Method','Checkpoints','Passes/Cand.',
               r'\multicolumn{3}{c}{SDBS-259}',r'\multicolumn{3}{c}{VB-Mols}'], [])
    body = body.replace(r'\midrule', r'\cmidrule(lr){4-6}\cmidrule(l){7-9}'+'\n'+
             formatted_row(['','','','Micro','Macro','Hits','Micro','Macro','Hits'])+'\n'+r'\midrule')
    body = body.replace(r'\bottomrule','\n'.join(map(formatted_row,rows))+'\n'+r'\bottomrule')
    rows = []
    for (method,ref), label in zip(CONTRASTS, ('Tri $-$ LogitSum','Indep-Tri $-$ Indep-LogitSum','Indep-Tri $-$ Tri')):
        contrasts = [increments(p,method,ref) for p in PANELS]
        rows.append([label,*[f'{m["net_hits"]:+d} / {fmt(m["top1"],signed=True,ci=True)}' for m in contrasts]])
    inc = TAB('lrr',[r'\textbf{Incremental contrasts}', 'SDBS-259', 'VB-Mols'], rows)
    return FLOAT('Ranking and fusion with explicit resource counts','tab:ranking',body+'\n'+inc,
                 'Micro and Formula-Macro Top-1 are percentages; hits are exact. Incremental rows give '
                 'net hits followed by the Micro difference (pp) and paired 95% formula-cluster interval. '
                 'Tri abbreviates TriLogitSum. One shared checkpoint can provide multiple passes.')


def uncertainty():
    rows = []
    for s,name in SIGNALS.items():
        metrics = []
        for p in PANELS:
            metrics += [fmt(discriminator(p,CLOSED,s)['AURC']),
                        *[fmt(discriminator(p,INTACT,s)[k]) for k in ROC]]
        rows.append([T(name), *metrics])
    for label, mode, strata in (
            (r'Top logit, matched size \(K-1\)', MATCHED,None),
            ('Top logit, original hits', INTACT,'original_hit'),
            ('Top logit, original misses', INTACT,'original_miss')):
        metrics = []
        for p in PANELS:
            m = discriminator(p, mode, stratum=strata)
            metrics += ['--', *[fmt(m[k]) if strata is None else percent(m['Micro'][k]) for k in ROC]]
        rows.append([label,*metrics])
    a = TAB('lrrrrrr',['Signal',r'\multicolumn{3}{c}{SDBS-259}',r'\multicolumn{3}{c}{VB-Mols}'],[])
    a = a.replace(r'\midrule',r'\cmidrule(lr){2-4}\cmidrule(l){5-7}'+'\n'+
                  formatted_row(['',*[r'AURC $\downarrow$',r'AUROC $\uparrow$',r'FPR$_{95}\downarrow$']*2])+'\n'+r'\midrule')
    a = a.replace(r'\bottomrule','\n'.join(map(formatted_row, rows))+'\n'+r'\bottomrule')
    rows = [[CELL_LABELS[c],*[fmt(area(p,c)) for p in PANELS],
             *[f'{C1[p][d.TRI]["closed_top1"][c]["hits"]:,}' for p in PANELS]] for c in CELLS]
    b = TAB('lrrrr',['Score representations',r'SDBS AURC $\downarrow$',r'VB-Mols AURC $\downarrow$','SDBS hits','VB-Mols hits'],rows)
    rows = []
    for p in PANELS:
        for engine, name in ENGINES.items():
            comparisons = fixed_route(p,engine)['paired_delta_aurc']
            rows.append([p,name,fmt(replay(p,engine)['mixed_IR_rate']),
                          *[fmt(comparisons[k],signed=True,ci=True) for k in
                            ('Branch-ECDF Online minus Branch-ECDF Random',
                             'Pooled-ECDF Online minus Branch-ECDF Online',
                             'Logistic Online minus Branch-ECDF Online')]])
    c = TAB('llrrrr',['Panel','Engine','Mixed IR','Online vs. random','Pooled vs. branch','Logistic vs. branch'],rows)
    bodies = [(r'A. Signal roles for shared TriLogitSum',a),
              (r'B. Crossed representations, shared TriLogitSum at \(\pi=35\%\)',b),
              (r'C. Online replay at \(\pi=35\%\) versus random 30\% routing',c)]
    body = '\n'.join(r'\par\smallskip\noindent\textbf{'+title+r'}\par'+'\n'+v for title,v in bodies)
    return FLOAT('Confidence, decoupling and online routing','tab:uncertainty',body,
                 'A and B give Micro percentages. Intact pools are the positive class for AUROC and '
                 'FPR at 95% TPR. C gives realized online IR (%) and paired Micro AURC differences (pp, '
                 '95% intervals; lower is better). Online vs. random uses branch ECDFs for both. '
                 'The last two columns hold the online route, spend and candidate predictions fixed.')


def guidelines():
    actions = [
        ('Closed-set ranking','Record the library and Top-1 by formula. Compare raw and normalized ranks on identical pools.'),
        ('Mixed-library abstention','Retain the raw score of the selected winner and test the entropy axis separately. '
         'Report AURC, fixed-threshold risk and held-out fold attainment.'),
        ('Multi-path fusion','Count checkpoints and passes per candidate. Compare the additional joint pass within each family. '
         'Audit unanimous-hit losses and double-miss rescues.'),
        ('Selective IR acquisition','For closed-set net hits, compare with same-engine random routing at the same quota. For online replay, compare the nominal 30% budgets and report actual spend. '
         'Fit and evaluate online routing with abstention in the same outer split. Track realized IR spend and branch error rates.'),
        ('Changed instrument or window','Record the shift in the raw-score distribution. Check input coverage and '
         'unimodal rankings before interpreting a transferred cutoff.'),
    ]
    return FLOAT('Operational checks for frozen spectral retrieval','tab:guidelines',
                 TAB(r'p{.25\textwidth}p{.71\textwidth}', ['Decision','Observable checks'],[[T(k),T(v)] for k,v in actions]))


def deployment_tables():
    rows = old.risk_rows(d.A,d.LOG)+old.risk_rows(d.B,d.TRI)
    assert len(rows) == 32
    out = longtable('Aggregate deployment and fold attainment (32 rows).','tab:deployment',
                    'lrlrrrrr', ['Ranker',r'$\pi$ (\%)','Average','Queries','Risk target','Risk','Coverage','Folds met'], rows)
    rows = []
    for p, engine in ((SDBS,d.TRI),(VB,d.TRI)):
        for pi,z in C1[p][engine]['deployments'].items():
            for target, t in z['cells'][RAW]['operating_points'][GATE].items():
                for avg,tag in zip(d.AVGS,AVG_LABELS):
                    met = t.get('folds_met',{}).get(avg)
                    folds = [percent(x[avg]['risk'])+' / '+percent(x[avg]['coverage']) for x in t['per_fold']]
                    rows.append([p,f'{100*float(pi):g}',target.replace('coverage_', 'C ').replace('risk_le_', 'R '),tag,
                                 'n/a' if met is None else f'{met}/{len(folds)}',*folds])
    out += longtable('Shared TriLogitSum held-out risks / coverage by formula fold. C is the coverage anchor, R is a risk target.',
                     'tab:fold_detail','lrl l c rrrrr'.replace(' ', ''),
                     ['Panel',r'$\pi$ (\%)','Target','Average','Met','Fold 1','Fold 2','Fold 3','Fold 4','Fold 5'],rows)
    return out


def decoupling_tables():
    out = ''
    for p in PANELS:
        rows = [[T(engine),CELL_SHORT[c],x['hits'],fmt(x['top1'],ci=True),
                 fmt(x['top1'],'Formula-Macro',ci=True)]
                for engine in (d.TRI,d.IT) for c,x in C1[p][engine]['closed_top1'].items()]
        label = 's' if p == SDBS else 'v'
        out += longtable(f'{p} closed-set Top-1 by representation.',f'tab:dec_hits_{label}',
                         'llrrr',['Engine','Rank / confidence','Hits','Micro [95\% CI]','Macro [95\% CI]'],rows)
        rows, diffs = [], []
        for name,engine in (('Tri',d.TRI),('Indep-Tri',d.IT)):
            for pi,z in C1[p][engine]['deployments'].items():
                mass = f'{100*float(pi):g}'
                for cell,stage in z['cells'].items():
                    for gate,g in ((GATE,stage['curves'][GATE]),):
                        prefix = [name,mass,CELL_SHORT[cell],gate.removesuffix(' (OOF)').removeprefix('Dual-')]
                        rows.append([*prefix,*[fmt(g[key],avg,ci=True) for key in ('AURC','E-AURC') for avg in d.AVGS]])
                for name_pair,stage in z['paired_delta_aurc'].items():
                    cell,ref = name_pair.split(' minus ')
                    for gate, metric in ((GATE,stage[GATE]),):
                        diffs.append([name,mass,CELL_SHORT[cell],CELL_SHORT[ref],gate.removesuffix(' (OOF)').removeprefix('Dual-'),
                                      *[fmt(metric,avg,signed=True,ci=True) for avg in d.AVGS]])
        lab = 'decoupling' if p==SDBS else 'decoupling_v'
        out += longtable(f'{p} risk--coverage curves across rank and confidence representations.',f'tab:{lab}',
                         'lrllrrrr',['Engine',r'$\pi$','Rank / confidence','Gate','AURC Micro','AURC Macro','E-AURC Micro','E-AURC Macro'],rows)
        out += longtable(f'{p} paired AURC contrasts in pp with 95\% intervals.',f'tab:dec_diff_{label}',
                         'lrlllrr',['Engine',r'$\pi$','Cell','Reference','Gate','Micro','Macro'],diffs)
    return out


def replay_tables():
    out = ''
    for p in PANELS:
        rows, diffs, routing, ops = [], [], [], []
        for engine,name in ENGINES.items():
            for row in C2[p][engine]['routing_audit']:
                routing.append([name,row['fold'],f'{row["tau_IR"]:.6f}',row['intact_train'],row['target_train_ir_count'],
                                row['intact_train_ir'],row['ties_at_cutoff_intact_train'],row['intact_heldout'],
                                row['intact_heldout_ir'],row['removed_heldout_ir'],row['exact_intact_batch_quota'],
                                row['exact_intact_batch_hits'],row['intact_routing_overlap_online_batch']])
            for pi in d.PIS:
                mass = f'{100*float(pi):g}'
                for policy in POLICIES:
                    o = replay(p,engine,policy,pi)
                    prefix = [name,mass,T(TITLES[policy])]
                    for gate,g in o['curves'].items():
                        short = gate.removesuffix(' (OOF)').removeprefix('Dual-')
                        for avg,tag in zip(d.AVGS,AVG_LABELS):
                            rows.append([*prefix,short,tag,fmt(o['closed_top1'],avg),
                                         *[fmt(o[k+'_IR_rate'],avg) for k in ('intact','removed','mixed')],
                                         *[fmt(g[k],avg,ci=True) for k in ('AURC','E-AURC')]])
                        for target,item in o['operating_points'][gate].items():
                            met = item.get('folds_met',{})
                            goal = target.replace('coverage_', 'C ').replace('risk_le_', 'R ')
                            ops.append([*prefix,short,goal,
                                        *[fmt(item[key],avg) for key in ('risk','coverage') for avg in d.AVGS],
                                        *[met.get(avg,'--') for avg in d.AVGS]])
                for ref in (ZERO,RANDOM,FULL):
                    for gate in GATES:
                        g = replay_delta(p,engine,ref,pi,gate)
                        diffs.append([name,mass,T(TITLES[ref]),gate.removesuffix(' (OOF)').removeprefix('Dual-'),
                                      *[fmt(g,avg,signed=True,ci=True) for avg in d.AVGS]])
        suffix = 's' if p==SDBS else 'v'
        label = 'online' if p==SDBS else 'online_v'
        out += longtable(f'{p} online replay. IR rates and areas in percent; Mi and Ma denote Micro and Formula-Macro.',
                         f'tab:{label}','lrlllrrrrrr',['Engine',r'$\pi$','Policy','Gate','Average','Top-1',
                         r'IR$_{+}$',r'IR$_{-}$','IR mixed','AURC [95\% CI]','E-AURC [95\% CI]'],rows)
        out += longtable(f'{p} paired AURC changes for online entropy minus each comparator.',
                         f'tab:online_diff_{suffix}','lrllrr',
                         ['Engine',r'$\pi$','Comparator','Gate','Micro [95\% CI]','Macro [95\% CI]'],diffs)
        out += longtable(f'{p} mixed-replay held-out operating points and fold attainment.',
                         f'tab:online_ops_{suffix}','lrlllrrrrrr',['Engine',r'$\pi$','Policy','Gate','Goal',
                         'Risk Mi','Risk Ma','Cov. Mi','Cov. Ma','Met Mi','Met Ma'],ops)
        out += longtable(f'{p} online routing cutoffs and exact-quota closed-set audit. Train IR goal, routed mass, and cutoff ties are counts.',
                         f'tab:online_route_{suffix}','lrrrrrrrrrrrr',['Engine','Fold',r'$\tau_{\mathrm{IR}}$','Train','Goal',
                         'Routed','Ties','Held',r'IR$_+$',r'IR$_-$','Quota','Hits','Overlap'],routing)
    return out


def mechanical_tables():
    out, replacement = '', []
    modes = (INTACT,MATCHED)
    for p in PANELS:
        data = C3[p]
        matrix, strata = [], []
        method_names = {
            'Confidence-Gated Hybrid (OOF)': 'Hybrid',
            'Indep-Unanimous-Guard Joint': 'Indep-Guard',
            'Unanimous-Guard Joint': 'Guard',
            d.NORM: 'Tri-Norm', d.IT: 'Indep-Tri', d.INORM: 'Indep-Tri-Norm',
        }
        for engine,x in data['matrix']['full']['methods'].items():
            for sig,short in SIGNAL_SHORT.items():
                for avg,tag in zip(d.AVGS,AVG_LABELS):
                    matrix.append([T(method_names.get(engine,engine)),short,tag,fmt(x[CLOSED]['signals'][sig]['AURC'],avg),
                                   *[fmt(x[mode]['signals'][sig][k],avg) for mode in modes for k in ROC],
                                   *[fmt(x['matched_minus_Mouth_B'][sig][k],avg,signed=True,ci=True) for k in ROC]])
        for engine,groups in data['mechanical_strata'].items():
            for st,row in groups.items():
                st = st.replace('original_', '').replace('; ', ', ').replace('–','--').replace('>=',r'\(\ge\)')
                if not row['n']:
                    strata.append([T(engine),st,'0/0/--','--','--','--','--'])
                    continue
                for avg,tag in zip(d.AVGS,AVG_LABELS):
                    values = ['/'.join(percent(row[mode][sig][avg][k]) for mode in modes for k in ROC) for sig in SIGNALS]
                    counts = '/'.join(str(row[k]) for k in ('n','formulas','top_logit_drops'))
                    strata.append([T(engine),st,counts,tag,*values])
        suffix = 's' if p==SDBS else 'v'
        out += longtable(f'{p} signal matrix and paired matched-size minus intact-pool contrasts. FPR is evaluated at 95\% TPR.',
                         f'tab:signal_{suffix}','lllrrrrrrr',['Engine','Signal','Avg.','AURC','AUROC','FPR','Matched AUC','Match FPR',
                         r'$\Delta$ AUC [CI]',r'$\Delta$ FPR [CI]'],matrix)
        out += longtable(f'{p} matched-size control by intact correctness and pool size. Counts are queries/formulas/decreased maxima. '
                         'Signal cells give intact AUROC / FPR followed by matched AUROC / FPR.',
                         f'tab:mechanics_{suffix}','llrlrrr',['Engine','Stratum','Counts',
                         'Avg.','Entropy','Margin','Top logit'],strata)
        z = data['constant_size_K_replacement']
        replacement.append([p,z['formula_pools_at_cap'],z['frozen_score_rows_checked'],z['extra_scored_query_candidate_pairs'],
                            'Yes' if z['replacement_available'] else 'No'])
    return out + longtable('Availability of fixed-score constant-size replacements. Matching at size \(K-1\) uses one distractor already scored.',
                           'tab:replacement','lrrrr',['Panel','Pools at cap','Rows checked','Scored extras','Replacement'],replacement)


def calibration_tables():
    ranking, comparison, fits, bins, reliability, calibrators, trained = [], [], [], [], [], [], []
    for p in PANELS:
        for view in d.VIEWS:
            for method,row in rankers(p,view).items():
                ranking.append([p,'Clean' if view!='full' else 'Full',T(method),row['checkpoints'],
                                row['passes_per_candidate'],*top1(row),fmt(row['MRR'])])
            if p==SDBS:
                for family,records in zip(STACKS,C4[p]['resource_table'][view]['phase2a_baseline_oof'].values()):
                    for x in records:
                        hyb = x['hybrid']
                        trained.append(['Clean' if view!='full' else 'Full',family,x['fold'],
                                        SIGNAL_SHORT.get(hyb['axis'],T(hyb['axis'])),T(str(hyb['fallback'])),
                                        f'{hyb["threshold"]:.5f}' if hyb['threshold'] is not None else '--',
                                        *[f'{w:.2f}' for w in x['weighted_tri']['weights_R_I_J']]])
        for family in STACKS:
            x = stack(p,family)
            for row in x['oof']:
                fits.append([p,family,row['outer_fold'],row['training_queries'],row['heldout_queries'],row['selected_C'],
                             *[f'{w:.5f}' for w in row['weights_R_I_J']],f'{row["test_mean_nll"]:.5f}'])
            for model, item in x['comparisons'].items():
                m = item['paired_delta']['top1']
                comparison.append([p,family,T(model),*[fmt(m,avg,signed=True,ci=True) for avg in d.AVGS]])
        cal = C4[p]['calibration']
        for name,key in (('Raw sigmoid','raw_sigmoid_of_pool_max'),('OOF logistic','oof_logistic'),
                         ('Logistic minus raw','calibrated_minus_raw')):
            for avg,tag in zip(d.AVGS,AVG_LABELS):
                reliability.append([p,name,tag,*[fmt(cal[key][k],avg,ci=True,factor=1,digits=4,
                                    signed=name=='Logistic minus raw') for k in ('Brier','ECE_10')]])
            for row in cal[key].get('bins',[]):
                bins.append([p,name,row['bin'],row['n'],percent(row['accuracy']),percent(row['mean_confidence'])])
        for row in cal['oof_fits']:
            calibrators.append([p,row['fold'],row['train_queries'],row['heldout_queries'],f'{row["intercept"]:.5f}',
                                *[f'{x:.5f}' for k in ('weights','mean_abs_rel','sd_abs_rel') for x in row[k]]])
    strata = []
    for p, table in (
            (SDBS,d.panel(d.A)['fusion']['strata']['heavy_atoms']),
            (VB,d.panel(d.B)['ranking']['heavy_atoms'])):
        for size,stage in table.items():
            methods = stage.get('methods',stage)
            for engine in (d.J,d.TRI,d.NORM,d.IT,d.INORM):
                if engine not in methods:
                    continue
                m = methods[engine]
                if 'metrics' not in m:
                    continue
                n = stage.get('queries',m.get('n'))
                strata.append([p,T(size),T(engine),n,m['correct'],fmt(m['metrics']['top1']),
                               fmt(m['metrics']['top1'],'Formula-Macro'),
                               fmt(d.paired(m),ci=True,signed=True) if d.paired(m) else '--'])
    return (longtable('Full and clean pool resource accounting and rankings. Top-1 and Micro MRR on a 0--100 scale.',
                      'tab:all_ranking','lllrrrrrr',['Panel','View','Method','Ckpts','Passes','Micro','Macro','Hits','MRR'],ranking)
          + longtable('Full-pool Top-1 stratified by heavy atoms. Differences in pp are relative to Joint MMM.',
                      'tab:heavy_atoms','lllrrrrr',['Panel','Heavy atoms','Engine','Queries','Hits','Micro','Macro',
                      'Difference [95\\% CI]'],strata)
          + longtable('SDBS fold-level Hybrid choices and Weighted-TriLogit weights.',
                      'tab:trained','lll ll rrrr'.replace(' ',''),['View','Family','Fold','Axis','Fallback','Cutoff',
                      r'$w_R$',r'$w_I$',r'$w_J$'],trained)
          + longtable('Nested L2 listwise stacker weights by outer formula fold.',
                      'tab:stack_weights','llrrrrrrrr',['Panel','Family','Fold','Train','Held','$C$',
                      r'$w_R$',r'$w_I$',r'$w_J$','Test NLL'],fits)
          + longtable('Paired Top-1 differences in pp, fitted stacker minus reference.',
                      'tab:stack_contrasts','lllrr',['Panel','Family','Reference','Micro [95\% CI]','Macro [95\% CI]'],comparison)
          + longtable('Probability reliability for intact-pool correctness.',
                      'tab:reliability','lllrr',['Panel','Model','Average','Brier [95\% CI]','ECE [95\% CI]'],reliability)
          + longtable('Empirical calibration-bin proportions in percent.',
                      'tab:bins','llrrrr',['Panel','Model','Bin','$n$','Accuracy','Mean probability'],bins)
          + longtable('OOF correctness calibration fits. Means and SDs standardize the raw maximum and negative normalized entropy.',
                      'tab:cal_fits','lrrrrrrrrrr',['Panel','Fold','Train','Held','Intercept',r'$w_a$',r'$w_r$',r'$\mu_a$',
                      r'$\mu_r$',r'$s_a$',r'$s_r$'],calibrators))


def external_tables():
    sd = C1[d.API]
    external = d.read(d.C)
    names = {row['id']:entry['name'] for row,entry in d.external_rows(d.API)}
    source = {row['id']:entry['primary_nist']['split'] for row,entry in d.external_rows(d.API)}
    rows = [[old.compound(names[m['id']]),T('ViBench '+source[m['id']]),m['K'],
             *[f'{v:.4f}' for v in m['s_R_I_J']], *['yes' if m[k] else 'no' for k in
                        ('raw_hit','norm_hit','joint_smallest_sd','normalized_R_I_without_J_hit')]]
             for m in sd['queries']]
    out = longtable('API channel SDs and normalization audit. Drop-J sums the normalized Raman and IR channels.',
                    'tab:external_sd',r'p{.26\textwidth}lrrrrllll',
                    ['Compound','IR split','$K$',r'$s_R$',r'$s_I$',r'$s_J$','Raw hit','Norm. hit','J min.','Drop-J hit'], rows)
    folder = 'b1_phase2c/'
    prepared = d.read(folder+'external_panel.json')
    positions = {row['id']:i for i,row in enumerate(prepared['queries'])}
    rows = []
    with np.load(d.ROOT/folder/'scores_mmm.npz',allow_pickle=False) as scores:
        arrays = {m:scores[m] for m in ('raman','ir','joint')}
        for q,entry in d.external_rows(d.ETH):
            idx = positions[q['id']]
            k = q['pool_size']
            s = [array[idx,:k,0].astype(float).std() for array in arrays.values()]
            rows.append([old.compound(entry['name']),k,q['spectral_meta']['raman']['covered_points'],
                         *[f'{x:.4f}' for x in s]])
    out += longtable('ETH primary compound channel SDs computed on the frozen intact-pool logits.',
                     'tab:eth_sd',r'p{.37\textwidth}rrrrr',['Compound','$K$','Raman points',r'$s_R$',r'$s_I$',r'$s_J$'],rows)
    rows = []
    for dom in (d.API,d.ETH):
        for meth in (d.J,d.TRI):
            reject = external['panels'][dom]['rejection'][meth]
            for sig in ('norm_entropy','top_logit'):
                signal = reject[sig]
                rows.append([T(dom),T(meth),SIGNAL_SHORT[sig],
                             *[f'{signal[k]:.3f}' if signal.get(k) is not None else '--'
                               for k in ('closed_error_AUROC','missing_AUROC','present_domain_KS_D')]])
    out += longtable('Descriptive stress-panel AUROCs and intact-score KS distance from SDBS.',
                     'tab:external_auc','lllrrr',['Panel','Method','Signal','Closed error','Missing library','KS $D$'],rows)
    return out


def legacy_tables():
    s = old.supplementary()
    s = s.replace('Gate-0 small-pool ceiling', 'Small-pool pilot')
    s = s.replace('in the frozen Phase 2C input manifest','in the frozen external stress-test input manifest')
    s = s.replace(r'\begin{table*}[t]',r'\begin{table*}[!tp]')
    s = re.sub(r'\\begin\{table\*\}.*?\\end\{table\*\}',
               lambda m: '' if 'Frozen upstream artifact SHA-256 register' in m[0] else m[0],s,flags=re.S)
    for key in ('matched-clean','diag-api','diag-eth','confidence-api','confidence-eth','excluded-api'):
        s = s.replace('tab:'+key,'tab:'+key.replace('-','_'))
    return s.replace(r'\textemdash', '--')


def ablation_tables():
    out = ''
    policy_names = {ONLINE:'Online', RANDOM:'Random'}
    contrast_names = ('Logistic online $-$ branch online', 'Pooled online $-$ branch online',
                      'Logistic online $-$ branch random', 'Logistic online $-$ logistic random',
                      'Branch online $-$ branch random')
    for p,tag in zip(PANELS,('s','v')):
        diagnostics, curves, paired = [], [], []
        for engine,label in ENGINES.items():
            for pi,item in ablation()['E1'][p][engine].items():
                prefix = [label,f'{100*float(pi):g}']
                for pol,v in item['policies'].items():
                    for avg,short in zip(d.AVGS,AVG_LABELS):
                        row = [*prefix,policy_names[pol],short,fmt(v['mixed_IR_rate'],avg)]
                        diagnostics.append(row + [percent(v['branch_diagnostics'][branch][avg][key])
                                                  for key in ('missing_pool_fraction','mixed_error_rate','intact_error_rate')
                                                  for branch in ('Raman','IR')])
                        for rule, metric in v['curves'].items():
                            curves.append([*prefix,policy_names[pol],short,rule,
                                           *[fmt(metric[key],avg,ci=True) for key in ('AURC','E-AURC')]])
                for name,metric in zip(contrast_names,item['paired_delta_aurc'].values(),strict=True):
                    paired.append([*prefix,name,*[fmt(metric,avg,signed=True,ci=True) for avg in d.AVGS]])
        out += longtable(f'{p} mixed replay branch composition, errors and IR use (percent).',
                         f'tab:e1_branch_{tag}','lrllrrrrrrr',
                         ['Engine',r'$\pi$','Route','Avg.','IR use','Miss R','Miss IR','Error R','Error IR','Intact R','Intact IR'],
                         diagnostics)
        out += longtable(f'{p} area estimates for fixed-route rules (percent).',
                         f'tab:e1_area_{tag}','lrlllrr',
                         ['Engine',r'$\pi$','Route','Avg.','Rule','AURC [95\% CI]','E-AURC [95\% CI]'],curves)
        out += longtable(f'{p} paired AURC contrasts (pp).',
                         f'tab:e1_pair_{tag}','lrlrr',
                         ['Engine',r'$\pi$','Contrast','Micro [95\% CI]','Macro [95\% CI]'],paired)
    names = ['Raw sigmoid','Max-only logistic','Max + entropy logistic']
    rows, diffs = [], []
    for p in PANELS:
        metrics = ablation()['E2'][p]
        for name,v in zip(names,metrics['metrics'].values(),strict=True):
            for avg,short in zip(d.AVGS,AVG_LABELS):
                rows.append([p,name,short,*[fmt(v[k],avg,factor=1,digits=4,ci=True) for k in ('Brier','ECE_10')]])
        for name,v in zip((r'Max $-$ raw',r'Max + entropy $-$ max',r'Max + entropy $-$ raw'),
                          metrics['paired'].values(),strict=True):
            for avg,short in zip(d.AVGS,AVG_LABELS):
                diffs.append([p,name,short,*[fmt(v[k],avg,factor=1,digits=4,ci=True,signed=True)
                                            for k in ('Brier','ECE_10')]])
    headers = ['Panel','Estimator','Average','Brier [95\% CI]','Ten-bin ECE [95\% CI]']
    return (out + longtable('OOF intact-pool correctness probability estimates.','tab:e2_absolute','lllrr',headers,rows)
                + longtable('Paired differences in probability metrics.','tab:e2_paired','lllrr',
                            [headers[0],'Contrast',*headers[2:]],diffs))


def provenance_summary():
    receipt = d.read('paper/protected_verification.json')
    rows = [[T(name),len(hashes)] for name,hashes in receipt['before'].items()]
    return longtable('Frozen inputs inventoried with SHA-256. The full paired ledger accompanies the score package.',
                     'tab:control_provenance','lr',['Input directory','Files'],rows)


def stack_tables():
    block = calibration_tables()
    start = block.rindex(r'\begingroup',0,block.index(r'\label{tab:stack_weights}'))
    stop = block.rindex(r'\begingroup',0,block.index(r'\label{tab:reliability}'))
    return block[start:stop]


def outputs():
    return {
        'frozen_results.tex': claim_tex(),
        'table1_ranking_fusion.tex': ranking(),
        'table2_uncertainty_deployment.tex': uncertainty(),
        'table3_operational_guidelines.tex': guidelines(),
        'si_tables.tex': legacy_tables()+r'\clearpage'+'\n'+external_tables(),
        'si_controls.tex': provenance_summary()+deployment_tables()+decoupling_tables()+stack_tables()+
                           r'\AblationSection'+'\n'+ablation_tables(),
    }


def main():
    for filename, content in outputs().items():
        (OUT / filename).write_text(content, encoding='utf-8')


if __name__ == '__main__':
    main()
