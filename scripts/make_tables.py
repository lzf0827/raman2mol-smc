"""Build booktabs fragments for the main article and supporting information."""
from math import fsum
from functools import cache
import csv
import re
from collections import defaultdict
import numpy as np
from scipy.special import softmax, xlogy
import data as d
from data import A,B,C,S1,R,I,J,LOG,GUARD,TRI,NORM,IT,INORM,API,ETH,AVGS,PIS,DUAL

NA = r'\textemdash'
ORDER = (R,I,J,'ProbAvg',LOG,GUARD,TRI,NORM,'Indep-Raman','Indep-IR',
         'Indep-LogitSum',IT,INORM,'Random')
CI_NOTE = ('Pointwise 95% paired percentile intervals resample molecular formulas and condition on '
           'frozen predictions and OOF decisions. Stars indicate strictly positive intervals. '
           'Intervals are unadjusted for multiple comparisons.')

def tex(text):
    rules = {'&':r'\&','%':r'\%','_':r'\_','#':r'\#','$':r'\$',
             '×':r'$\times$','–':'--','—':NA,'≤':r'$\leq$','π':r'$\pi$',
             'Δ':r'$\Delta$','>':r'\textgreater{}','<':r'\textless{}','±':r'$\pm$','→':r'$\to$'}
    return ''.join(rules.get(c,c) for c in str(text))

def compound(text):
    return ''.join(tex(c)+(r'\allowbreak{}' if c in ',)-]' else '') for c in text)

def formula(text):
    return re.sub(r'(?<=[A-Za-z])\d+', lambda m: f'$_{{{m[0]}}}$', tex(text))

def number(value, precision, signed=False):
    sign = '+' if signed else ''
    text = f'{value:{sign}z.{precision}f}'
    return '$'+text+'$' if text.startswith('-') else text

def pct(x):
    return NA if x is None else number(100*x,2)

def fmt_ci(m,avg='Micro',signed=False):
    if not m or m[avg]['estimate'] is None:
        return NA
    est=d.val(m,avg)
    lo,hi=d.interval(m,avg)
    f=lambda v:number(100*v,2,signed)
    if lo is None or hi is None:
        return f(est)
    star = r'$^*$' if signed and lo>0 else ''
    return f'{f(est)} [{f(lo)}, {f(hi)}]{star}'

def tab(spec, headers, rows):
    line=lambda x:' & '.join(x)+r' \\'
    return '\n'.join([r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}'+spec+'@{}}',
                      r'\toprule',line(headers),r'\midrule',*[line(row) for row in rows],
                      r'\bottomrule',r'\end{tabular*}'])

def float_table(title,label,body,note='',continued=False):
    caption=(r'\par\noindent\textbf{'+tex(title)+r'}\par\smallskip' if continued else
             r'\caption{'+tex(title)+r'}\label{'+label+'}')
    return '\n'.join([r'\begin{table*}[t]',r'\centering\footnotesize',caption,
                      r'\setlength{\tabcolsep}{2pt}',body,
                      r'\par\smallskip\begin{minipage}{\textwidth}\footnotesize '+tex(note)+r'\end{minipage}' if note else '',
                      r'\end{table*}'])+'\n'

def ranking():
    title='Ranking and zero-parameter fusion on internal benchmarks and external stress tests'
    out=[]
    for src,label in ((A,'SDBS-259'),(B,'VB-Mols')):
        rows=[]
        stages=[d.panel(src,view) for view in d.VIEWS]
        for m in ORDER:
            row=[tex(m)]
            for view,stage in zip(d.VIEWS,stages):
                n=stage['queries']
                methods=stage['fusion']['methods'] if src==A else stage['ranking']['overall']['methods']
                if m=='Random':
                    if src==A:
                        item=d.panel(S1,view)['ranking'][m]['metrics']
                        t,mrr=d.val(item['top1']),d.val(item['mrr'])
                    else:
                        t=d.val(stage['random_top1'])
                        mrr=fsum(fsum(1/i for i in range(1,int(k)+1))/int(k)*v
                                 for k,v in stage['pool_sizes'].items())/n
                    row += [pct(t), NA, pct(mrr), NA]
                else:
                    v=methods[m]
                    ci='0.00 (ref.)' if m==J else fmt_ci(d.paired(v),signed=True)
                    row += [pct(d.val(v['metrics']['top1'])),f'{v["correct"]}/{n}',
                            pct(d.val(v['metrics']['mrr'])),ci]
            rows.append(row)
        header=[r'\textbf{'+label+'}']+[r'\multicolumn{4}{c}{'+name+f' ($n={stage["queries"]}$)'+r'}'
                                            for name,stage in zip(('Full','Clean distractors'),stages)]
        sub=['Method']+['Top-1','Hits/$n$','MRR',r'$\Delta$ vs. Joint [95\% CI]']*2
        body=tab('lrrrrrrrr',header,[])
        body=body.replace(r'\bottomrule',' & '.join(sub)+r' \\'+ '\n'+r'\midrule'+'\n'+
                          '\n'.join(' & '.join(row)+r' \\' for row in rows)+'\n'+r'\bottomrule',1)
        out.append(float_table(title if src==A else 'Table 1 (continued) - VB-Mols',
                    'tab:ranking',body,
                    'Micro Top-1 and MRR on 0--100 scales. Differences are percentage points (pp). '+CI_NOTE
                    if src==A else
                    'Clean and full pools differ in difficulty. Random Top-1 is the mean inverse pool size. '
                    'The random MRR is the mean harmonic-number-per-pool-size expectation. '
                    'See Table S2 for the matched retained-query full-to-clean analysis.',
                    continued=src!=A))

    c=d.read(C)
    cohorts=[c['panels'][name]['all'] for name in (API,ETH)]
    rows=[]
    for m in (I,*[x for x in ORDER if x!=I]):
        row=[tex(m)]
        for i,panel in enumerate(cohorts):
            item=panel['methods'].get(m)
            if item:
                t=pct(item['top1'])
                if i==0 and m==I: t=r'\textbf{'+t+'}'
                row += [t,f'{item["top1_count"]}/{panel["n"]}',pct(item['mrr']),NA]
            elif m=='Random':
                pools=[q['pool_size'] for q,_ in d.external_rows((API,ETH)[i])]
                mrr=fsum(fsum(1/i for i in range(1,k+1))/k for k in pools)/len(pools)
                row += [pct(panel['random_top1']),NA,pct(mrr),NA]
            else:
                row.extend([NA]*4)
        rows.append(row)
    header=['Method']+[r'\multicolumn{4}{c}{'+tex(name)+f' ($n={p["n"]}$)'+r'}'
                       for name,p in zip((API,ETH),cohorts)]
    sub=['']+['Top-1','Hits/$n$','MRR',r'Paired CI$^{a}$']*2
    body=tab('lrrrrrrrr',header,[sub,*rows])
    return ''.join(out)+float_table('Table 1 (continued) - External stress tests','tab:ranking',body,
        'Structure-level primary analysis. $^{a}$'.replace('$^{a}$','(a)')+
        ' Paired confidence intervals are unavailable in frozen Phase 2C. '
        'A dash in a performance column indicates an unavailable result or a nondeterministic hit count for random ranking.',
        continued=True)

def closed_open_rows():
    panel=d.panel(S1)
    out=[]
    for method in panel['closed_set']:
        for avg in AVGS:
            closed=panel['closed_set'][method]['norm_entropy'][avg]
            missing=panel['missing_detection'][method]['top_logit']
            a,b=[missing[k] for k in ('A','B')]
            out.append([tex(method),tex(avg),'0',str(panel['queries']),pct(closed['aurc']['estimate']),
                        pct(closed['e_aurc']['estimate']),pct(closed['fixed_coverage']['70']['accepted_risk']['estimate']),
                        f'{a["positive"]}/{a["negative"]}',pct(a[avg]['auroc']['estimate']),pct(a[avg]['fpr_at_95_tpr']['estimate']),
                        f'{b["positive"]}/{b["negative"]}',pct(b[avg]['auroc']['estimate']),
                        pct(b[avg]['fpr_at_95_tpr']['estimate'])])
    return out

def mixed_rows(src,method,rule):
    cohort=d.panel(src)
    deployments=cohort['abstention'][method]['deployments']
    out=[]
    for pi in PIS:
        view=deployments[pi]
        deltas=view['paired_AURC_reduction'][rule]
        for avg in AVGS:
            out.append([tex(method),tex(rule.removesuffix(' (OOF)')),f'{100*float(pi):g}',tex(avg),str(cohort['queries']),
                        pct(d.val(view['signals'][rule]['AURC'],avg)),
                        fmt_ci(deltas['norm_entropy'],avg,True),fmt_ci(deltas['top_logit'],avg,True)])
    return out

@cache
def sdbs_fold_replay(pi):
    """Replay stored thresholds on frozen LogitSum scores and formulas."""
    cohort=d.panel(A)
    assignments=cohort['fold_assignment']
    deploy=cohort['abstention'][LOG]['deployments'][pi]
    groups=defaultdict(list)
    with (d.ROOT/d.SCORES).open(newline='',encoding='utf-8-sig') as inp:
        for row in csv.DictReader(inp):
            groups[row['query_id']].append(row)
    sides=[[],[]]
    mistakes=[]
    for q in assignments:
        candidates=sorted(groups[q['query_id']],key=lambda row:row['candidate_id'])
        raw=np.array([float(row['raman_logit'])+float(row['ir_logit']) for row in candidates])
        truth=np.array([row['is_true']=='1' for row in candidates])
        mistakes.append(not truth[raw.argmax()])
        for side,z in zip(sides,(raw,raw[~truth])):
            p=softmax(z)
            side.append([z.max(),min(xlogy(p,p).sum()/np.log(max(len(z),2)),0)])
    values=np.vstack(sides)
    n=len(assignments)
    errors=np.r_[mistakes,np.ones(n)]
    p=float(pi)
    mass=np.repeat([1-p,p],n)
    folds=np.tile([q['fold'] for q in assignments],2)
    formulas=[q['formula'] for q in assignments]
    _,ix,sizes=np.unique(formulas,return_inverse=True,return_counts=True)
    weights=[np.ones(2*n),np.tile(1/sizes[ix],2)]
    results={}
    for obj,metrics in deploy['rectangle_operating_points'].items():
        decisions=np.zeros(2*n,bool)
        for record in deploy['oof']:
            test=folds==record['fold']
            active=(~test)&(mass>0)
            cut=record['rectangle'][obj]['threshold']
            if cut is not None:
                q=[]
                for axis in values.T:
                    ref=axis[active]
                    order=np.argsort(ref,kind='stable')
                    count=np.r_[0,np.cumsum(mass[active][order])]
                    q.append(count[np.searchsorted(ref[order],axis[test],side='right')]/count[-1])
                decisions[test]=(np.column_stack(q)>=cut).all(axis=1)
        accepted=decisions*mass
        results[obj]={}
        for avg,w in zip(AVGS,weights):
            coverage=(w@accepted)/(w@mass)
            risk=np.dot(w*errors,accepted)/np.dot(w,accepted) if accepted.any() else None
            assert np.isclose(coverage,d.val(metrics['coverage'],avg))
            if risk is not None: assert np.isclose(risk,d.val(metrics['risk'],avg))
            results[obj][avg]=[]
            for fold in deploy['oof']:
                test=folds==fold['fold']
                a=w[test]*accepted[test]
                results[obj][avg].append(float(a@errors[test]/a.sum()) if a.sum() else None)
    return results

def risk_rows(src,method):
    cohort=d.panel(src)
    deployments=cohort['abstention'][method]['deployments']
    out=[]
    for pi in PIS:
        ops=deployments[pi]['rectangle_operating_points']
        for key,dct in ops.items():
            if not key.startswith('risk_le_'): continue
            target=int(key.rsplit('_',1)[1])
            for avg in AVGS:
                folds=([d.val(f['risk'],avg) for f in dct['per_fold']] if src==B
                       else sdbs_fold_replay(pi)[key][avg])
                met=sum(risk is not None and risk<=target/100 for risk in folds)
                out.append([tex(method),f'{100*float(pi):g}',tex(avg),str(cohort['queries']),f'{target}',
                            pct(d.val(dct['risk'],avg)),pct(d.val(dct['coverage'],avg)),f'{met}/{len(folds)}'])
    return out

def uncertainty():
    s=d.panel(S1)
    body=tab('llrrrrrrrrrrr',['Method','Average',r'$\pi$','Queries','AURC','E-AURC','Risk@70',
                                  'A $+/-$','A AUROC',r'A FPR$_{95}$','B $+/-$','B AUROC',r'B FPR$_{95}$'],closed_open_rows())
    ref=s['missing_detection'][J]['top_logit']['B']['Micro']['fpr_at_95_tpr']
    note=('Closed set uses negative normalized entropy and defines error as an incorrect top-ranked candidate. '
          'Open set uses top logit. Mouth A positives are correctly ranked in-pool queries. '
          'Mouth B positives are all in-pool queries. Negatives in both mouths are true-structure-removed copies. '
          'Open A and B columns show positive/negative counts. All metrics are percentages. '
          f'Among the rankers shown, the lowest Mouth B Micro FPR at 95% TPR is {fmt_ci({"Micro":ref})}% for Joint MMM.')
    t=float_table('Uncertainty metrics and formula-grouped mixed-deployment validation','tab:uncertainty',body,note)
    mixed=mixed_rows(A,LOG,'Dual-MinRank (OOF)')+mixed_rows(B,TRI,DUAL)+mixed_rows(B,TRI,'Dual-Linear (OOF)')
    six=(R,J,LOG,TRI,'Indep-Raman','Indep-LogitSum')
    abstention=d.panel(B)['abstention']
    checks=[all(d.interval(item,avg)[0]>0 for item in
                abstention[m]['deployments'][pi]['paired_AURC_reduction'][rule].values() for avg in AVGS)
            for m in six for pi in PIS[1:] for rule in (DUAL,'Dual-Linear (OOF)')]
    t+=float_table('Table 2 (continued) - Mixed-deployment AURC','tab:uncertainty',
            tab('llrlrrrr',['Method','OOF rule',r'$\pi$ (\%)','Average','Queries','AURC',
                           r'$\Delta$ vs. entropy [CI]',r'$\Delta$ vs. top logit [CI]'],mixed),
            'SDBS LogitSum uses OOF Dual-MinRank. VB-Mols TriLogitSum shows OOF Dual-2D-Gate and Dual-Linear. '
            'The denominator is the number of unique base queries. Each contributes in-pool and removed copies '
            'weighted by 1 minus pi and pi, respectively. Positive for acceptance means a correct in-pool Top-1. '
            'Errors are closed-set misranks and missing-pool copies. Lower AURC is better. '
            'Positive paired differences favor the dual rule. '
            f'Among the six unnormalized VB-Mols paths and nonzero mixtures, {sum(checks)}/{len(checks)} '
            'model-mixture-rule combinations favor dual axes over both fixed axes in both averages. '+CI_NOTE,continued=True)
    t+=float_table('Table 2 (continued) - Realized OOF operating points','tab:uncertainty',
            tab('lrlrrrrr',['Method',r'$\pi$ (\%)','Average','Queries',r'Target (\%)',r'Risk (\%)',
                            r'Coverage (\%)','Folds met'],risk_rows(A,LOG)+risk_rows(B,TRI)),
            'OOF Dual-2D-Gate for both datasets. Targets and score gates are fitted on labeled formula-grouped '
            'training folds at the specified synthetic missing-pool mixture. Risk is weighted accepted error, '
            'coverage is weighted accepted mass, and folds met uses the unrounded held-out risks (empty acceptance counts as no attainment). '
            'SDBS fold counts replay frozen thresholds and scores. The realized risk may exceed the training target.',continued=True)
    return t

def operational():
    s,a,b,c=d.panel(S1),d.panel(A),d.panel(B),d.read(C)
    api=c['panels'][API]['all']
    eth=c['panels'][ETH]
    ir=a['selective_ir']['fixed_policies']['0.3'][J]['norm_entropy']
    pi='0.2'
    gate=b['abstention'][TRI]['deployments'][pi]['rectangle_operating_points']['risk_le_10']
    drift=[eth['rejection'][m]['top_logit']['present_domain_KS_D'] for m in (J,TRI)]
    rows=[
      ('In-domain closed set','Known formula, pool, Raman; IR when available',
       'Labeled formula groups for local risk/coverage',
       'Rank candidates; use relative negative normalized entropy for within-pool triage.',
       tex(f'{s["queries"]} SDBS queries. Return Top-1 or abstain at the chosen operating point.'),
       'Tables 1--2, Figs. 2--3a'),
      ('Mixed closed/open set','Known formula, pool, labeled formula groups and a plausible missing-pool rate',
       'OOF labeled folds at prescribed synthetic π, with local prevalence estimated before transfer',
       'Compare an empirical dual-axis gate using relative entropy and raw top logit with each single axis.',
       rf'At $\pi = {100*float(pi):g}\%$, '+tex(f'VB-Mols Tri had {pct(d.val(gate["risk"]))}% risk and '
       f'{pct(d.val(gate["coverage"]))}% coverage at the 10% target. Folds may exceed target.'),
       'Table 2, Figs. 3b--c'),
      ('Cross-instrument shift','Known formula, instrument and spectral-window metadata, IR and Raman',
       'Local labeled external validation for any acceptance threshold',
       'Compare IR-only and raw three-way fusion; inspect Joint rank flips.',
       tex(f'API IR hits {api["methods"][I]["top1_count"]}/{api["n"]}, with raw Tri at '
           f'{api["methods"][TRI]["top1_count"]}/{api["n"]}. Descriptive stress test.'),
       'Table 1, Fig. 5a, Tables S3--S4'),
      ('Truncated-window case','Coverage mask, known formula and in-domain score reference',
       'Reference raw-logit distributions; external threshold performance unmeasured',
       'Use domain-level score drift to investigate acquisition conditions.',
       f'ETH vs. SDBS KS $D = {drift[0]:.3f}$ (Joint) and $D = {drift[1]:.3f}$ (Tri). Log domain drift.',
       'Fig. 5b, Tables S6--S7'),
      ('Limited IR budget','Raman and pool for all queries; IR on a budgeted subset',
       'Fixed entropy policy in retrospective replay; labeled formula folds for optional two-stage rejection',
       'IR for high-entropy Raman queries. Route other queries via Raman only.',
       tex(f'{ir["measured"]}/{a["queries"]} ({pct(d.val(ir["measurement_rate"]))}%) routed to recorded IR. '
           'Report precision, coverage and analytical random comparator.'),
       'Figs. 1b and 4'),
    ]
    entries=[]
    for scenario,inputs,cal,channel,out,source in rows:
        entries.append(' & '.join([*map(tex,(scenario,inputs,cal,channel)),out])+r' \\')
        entries.append(r'\multicolumn{5}{@{}l@{}}{\textit{Evidence} \quad '+tex(source)+r'} \\')
        entries.append(r'\addlinespace')
    body=tab(r'p{.125\textwidth}p{.171\textwidth}p{.205\textwidth}p{.205\textwidth}p{.222\textwidth}',
             ['Scenario','Required inputs','Calibration source','Recommended channels','Observable output'],
             [])
    body=body.replace(r'\bottomrule','\n'.join(entries[:-1])+ '\n'+r'\bottomrule',1)
    return float_table('Operational decisions for known-formula Raman and IR retrieval','tab:guidelines',body,
        'Mixed deployment uses counterfactual true-structure removal. IR budget is a retrospective query fraction '
        'under an equal-cost-per-spectrum assumption.')

def supplementary():
    gate=[]
    baseline_labels={'raman':R,'ir':I,'joint':J,'random':'Random'}
    status_labels={'no_NIST_connectivity_match':'No NIST connectivity match',
                   'fewer_than_two_eligible_connectivities':'Fewer than two eligible connectivities'}
    for name,fn in (('SDBS-24','metrics_sdbs24'),('PubChem-50','metrics_pubchem50')):
        p=d.read(f'gate0/{fn}.json')
        for m,item in p['baseline'].items():
            gate.append([tex(name),baseline_labels[m],str(p['structures']),str(p['formula_groups']),
                         NA if m=='random' else str(item['correct']),
                         pct(item.get('micro_top1',item.get('expected_micro_top1'))),pct(item['macro_top1'])])
    out=float_table('Gate-0 small-pool ceiling and PubChem-50 replay','tab:gate0',
                    tab('llrrrrr',['Pool','Method','Queries','Formulas','Top-1 hits','Micro','Formula-Macro'],gate),
                    f'The two pools contain the same {p["structures"]} queries. Metrics are percentages. '
                    'The closed-set true connectivity is included by construction.')
    b=d.read(B)
    rows=[]
    for method,x in b['clean_sensitivity_paired'].items():
        rows.append([tex(method),fmt_ci(x['clean_minus_full']['top1'],signed=True),
                     fmt_ci(x['clean_minus_full']['top1'],'Formula-Macro',True)])
    clean=d.panel(B,'clean_distractor')
    out+=float_table('VB-Mols matched-query clean distractor sensitivity','tab:matched-clean',
             tab('lrr',['Method','Micro difference (pp)','Formula-Macro difference (pp)'],rows),
             f'{clean["queries"]} retained queries compared in both pool views. '+CI_NOTE+
             f' Across entire views, random Micro Top-1 changes from {pct(d.val(d.panel(B)["random_top1"]))}% '
             f'to {pct(d.val(clean["random_top1"]))}%.')
    c=d.read(C)
    acc=c['accounting']
    methods=c['ranking_methods']
    shorts=('R','IR','J','Prob','Log','Tri','Tri-N','iR','iIR','iLog','iTri','iTri-N')
    for domain in (API,ETH):
        diag=d.external_rows(domain)
        if domain==ETH:
            primary_numbers={row['number'] for row,_ in diag}
            duplicates=[row for row in c['catalog'] if row['source']==ETH and row['number'] not in primary_numbers]
            for entry in duplicates:
                choices=[row for row in c['query_details'] if d.external_catalog_key(row)==d.external_catalog_key(entry)]
                preferred=entry['archive_preferred']
                if choices:
                    best=min(choices,key=lambda row:(not row['id'].endswith('-'+preferred),row['id']))
                    diag.append((best,entry))
            diag.sort(key=lambda pair:pair[0]['number'])
        rows=[]
        for q,m in diag:
            if domain==API:
                condition='ViBench '+m['primary_nist']['split']
            else:
                solvent={'cdcl3':'CDCl3','dmsod6':'DMSO-d6'}[q['id'].rsplit('-',1)[1]]
                condition=f'{q["spectral_meta"]["raman"]["covered_points"]} Raman pts; '+solvent
            stamp=r'$^{a}$' if not q['primary'] else ''
            rows.append([compound(m['name'])+stamp,str(q['pool_size']),tex(condition),
                         'yes' if m['sdbs_train_eval_unseen'] else 'no',
                         *[str(q['ranks'][engine]) for engine in methods]])
        panel=c['panels'][domain]
        n=panel['all']['n']
        notes=('Ranks of the true connectivity. N denotes pool z-scoring and i denotes independent unimodal heads. '
               'The unseen column refers to SDBS train/eval connectivity.')
        if domain==API:
            changes=c['api_mean_vs_median_winner_changes']
            notes+=f' IR phase is unverified for ViBench arrays. {n-panel["SDBS_train_eval_unseen"]["n"]}/{n} connectivities overlap SDBS train/eval. '
            notes+=f'{acc["api_scored_replicates"]}/{acc["api_raw_replicates"]} API replicates were scored in sensitivity analysis. '
            notes+=f'Mean-vs-median aggregation changes {changes[J]}/{n} Joint and {changes[TRI]}/{n} Tri winners. '
            notes+=f'Unique WebBook spectral links: {acc["nist_conditions_records_linked"]}/{acc["nist_conditions_records_audited"]}.'
        else:
            notes+=f' {n} primary connectivities from {acc["eth_entries"]} entries. Nominal Raman grid has 1024 points. '
            notes+=' (a) Alternate stereoisomer sharing a primary 2D connectivity, shown for its archive-preferred available solvent. '
            notes+='Scores describe truncated-window stress. Review-signal performance remains unmeasured.'
        out+=float_table(f'{domain} compound-level ranks and input conditions','tab:diag-'+('api' if domain==API else 'eth'),
                         tab(r'p{.237\textwidth}rp{.118\textwidth}l'+'r'*len(methods),
                             ['Compound','Pool','Input detail','Unseen',*shorts],rows),notes)
        rows=[]
        for q,m in diag:
            v=lambda engine,condition,signal:q['confidence'][engine][condition][signal]
            rows.append([compound(m['name'])+(r'$^{a}$' if not q['primary'] else ''),formula(q['formula']),str(q['pool_size']),
              *[number(v(method,condition,signal),4) for method in (J,TRI)
              for signal in ('top_logit','norm_entropy') for condition in ('present','missing')]])
        out+=float_table(f'{domain} raw confidence and normalized entropy by compound','tab:confidence-'+('api' if domain==API else 'eth'),
                    tab(r'p{.275\textwidth}lrrrrrrrrr',['Compound','Formula','Pool',r'$z_{J,+}$',r'$z_{J,-}$',r'$H_{J,+}$',r'$H_{J,-}$',
                                      r'$z_{T,+}$',r'$z_{T,-}$',r'$H_{T,+}$',r'$H_{T,-}$'],rows),
                    'J is Joint MMM and T is raw TriLogitSum. Plus denotes full in-pool candidate sets and minus '
                    'denotes true-structure removal. z is the raw winner logit and H is positive normalized entropy.'
                    +(' (a) Alternate stereoisomer sharing a primary 2D connectivity.' if domain==ETH else ''))
        done={d.external_catalog_key(q) for q,_ in diag}
        excluded=[[compound(row['name']),formula(row['formula']),tex(status_labels.get(row['status'],row['status']))] for row in c['catalog']
                  if row['source']==domain and d.external_catalog_key(row) not in done]
        if excluded:
            out+=float_table(f'{domain} catalog connectivities outside the primary analysis','tab:excluded-'+('api' if domain==API else 'eth'),
                      tab(r'p{.35\textwidth}lp{.43\textwidth}',['Compound','Formula','Catalog status'],excluded))
    hashes=d.read(d.FROZEN)
    assert len(hashes)==64
    items=list(hashes.items())
    for page in range(0,len(items),22):
        rows=[[r'\texttt{'+tex(name)+r'}',r'\texttt{'+tex(digest)+r'}'] for name,digest in items[page:page+22]]
        out+=float_table('Frozen upstream artifact SHA-256 register'+(' (continued)' if page else ''),
                         'tab:frozen-sha',tab('ll',['Relative artifact','SHA-256'],rows),
                         f'Entries {page+1}--{min(page+22,len(items))} of {len(items)} in the frozen Phase 2C input manifest.',
                         continued=page>0)
    return out

def main():
    makers={'table1_ranking_fusion':ranking,'table2_uncertainty_deployment':uncertainty,
            'table3_operational_guidelines':operational,'si_tables':supplementary}
    for name,maker in makers.items():
        (d.PAPER/'tables'/f'{name}.tex').write_text(
            '% Generated from frozen data. Requires booktabs.\n'+maker(),encoding='utf-8')

if __name__=='__main__':
    main()

