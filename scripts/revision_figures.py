
"""Render the five manuscript figures and the supplementary functional-group figure."""
from collections import defaultdict
from pathlib import Path
import csv
import os
import pickle

import lmdb
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle, ConnectionPatch
from scipy.stats import ks_2samp

from rsc_style import plt, BLUE, NAVY, TEAL, AMBER, RED, GRAY, GRID, INK, grid, panel, save, WIDTH_CM
from fig1_framework import decision_plane, draw_structure
from revision_data import *
from revision_tables import INTACT, MATCHED, CLOSED, CELL_SHORT, SIGNAL_SHORT, TITLES

OUT = d.PAPER/'figures'
AGATE = 'Dual-2D-Gate'
SIG_COLS = (TEAL, AMBER, NAVY)
PANEL_COLS = (TEAL, NAVY)


def figure(height):
    return plt.figure(figsize=(WIDTH_CM/2.54,height/2.54))


def error_point(ax, y, metric, color, marker='o', offset=0):
    x = 100*value(metric)
    lo, hi = np.array(metric['Micro']['ci95'])*100
    ax.errorbar(x,y+offset,xerr=[[max(0,x-lo)],[max(0,hi-x)]],color=color,fmt=marker,
                ms=3.7,lw=1,capsize=2,zorder=4)


def hero():
    fig = figure(13.1)
    rows,z,truth,winners = running_example()
    digest = key = None
    if os.environ.get('PAPER_SDBS_LMDB'):
        panel(fig,.029,.985,'a','Score representations for three retrieval decisions')
        source = Path(os.environ['PAPER_SDBS_LMDB'])
        digest = d.sha(source)
        assert digest == d.read('gate0/provenance_pubchem50.json')['test_lmdb_sha256']
        key = rows[truth]['query_lmdb_key']
        with lmdb.open(str(source),subdir=False,readonly=True,lock=False,readahead=False) as db:
            with db.begin() as txn:
                spectra = pickle.loads(txn.get(key.encode('ascii')))
        candidates = {r['structure_id']:r['candidate_kekule_smiles'] for r in d.read(d.PANEL)['candidates']}
        fig.text(.04,.929,'SDBS045  |  Measured spectra and same-formula isomers',weight='bold',fontsize=7.4)
        for index,(mode,color) in enumerate((('raman',BLUE),('ir',TEAL))):
            ax = fig.add_axes([.055,.819-.084*index,.39,.060])
            trace = np.asarray(spectra[mode],dtype=float)
            ax.plot(np.linspace(400,4000,len(trace)),trace,color=color,lw=.68)
            ax.set(xlim=(400,4000),yticks=[],xticks=[400,2000,4000])
            ax.tick_params(axis='x',labelbottom=bool(index),length=2,pad=2)
            ax.spines['left'].set_visible(False)
            ax.text(0,1.02 if index else 1.06,mode.upper() if index else 'Raman',transform=ax.transAxes,color=color,
                    va='bottom',weight='bold',fontsize=6.7)
            if index: ax.set_xlabel(r'Wavenumber (cm$^{-1}$)',fontsize=7,labelpad=1)
        for idx,(j,name) in enumerate(((truth,'True connectivity'),(winners[2],'Joint winner'))):
            ax = fig.add_axes([.54+.229*idx,.739,.19,.148])
            ax.set(xlim=(-8,8),ylim=(-5,5),aspect='equal'); ax.axis('off')
            draw_structure(ax,candidates[rows[j]['candidate_id']],0,.4)
            fig.text(.635+.229*idx,.717,name,ha='center',fontsize=6.9)
        ax = fig.add_axes([0,.34,1,.36]); ax.set(xlim=(0,1),ylim=(0,1)); ax.axis('off')
        ax.add_patch(FancyBboxPatch((.23,.768),.54,.165,boxstyle='round,pad=.012,rounding_size=.02',
                                    fc='#E9F0F8',ec='none'))
        ax.text(.5,.85,r'Frozen binary scorer     $z_R,\ z_I,\ z_J$',ha='center',va='center',
                weight='bold',fontsize=8.3,color=NAVY)
        labels = [
            ('Closed-set ranking','TriLogitSum and NormRank','Audit unanimous hits\nand closed-set Top-1',NAVY),
            ('Open-set abstention','NormRank + RawWinnerConf','Raw winner + negative entropy\nRecover mixed risk ordering',TEAL),
            ('Selective IR acquisition','Raman entropy routes IR','Retrospective net-hit gain\nOnline mixed-replay penalty',AMBER),
        ]
        for i,(title,subtitle,detail,color) in enumerate(labels):
            left = .035+.318*i
            center = left+.145
            ax.plot([.5,.5,center,center],[.767,.68,.68,.582],ls=(0,(3,2)),lw=.75,color=GRAY)
            ax.add_patch(FancyBboxPatch((left,.136),.29,.43,boxstyle='round,pad=.008,rounding_size=.018',
                                        fc='#F6F8FB',ec=GRID,lw=.65))
            ax.text(center,.485,title,ha='center',va='center',color=color,weight='bold',fontsize=7.1)
            ax.text(center,.373,subtitle,ha='center',va='center',fontsize=6.5,weight='medium')
            ax.text(center,.238,detail,ha='center',va='center',fontsize=6.4,linespacing=1.32)
        for start in ((.462,.742),(.752,.704)):
            fig.add_artist(ConnectionPatch(start,(.50,.68),'figure fraction','figure fraction',
                           arrowstyle='-|>',lw=.7,color=GRAY,mutation_scale=7))
    else:
        fig.set_size_inches(WIDTH_CM/2.54,5.65/2.54)
    def crop(y):
        return y if digest else y / .375
    panel(fig,.029,crop(.354),'b','SDBS held-out decision plane')
    panel(fig,.535,crop(.354),'c','VB-Mols AURC contrasts')
    groups = defaultdict(list)
    with (d.ROOT/d.SCORES).open(encoding='utf-8-sig',newline='') as file:
        for row in csv.DictReader(file):
            groups[row['query_id']].append(row)
    present,removed,correct,cut,fold_audit = decision_plane(groups)
    ax = fig.add_axes([.113,crop(.102),.348,crop(.176)])
    ax.add_patch(Rectangle(cut,*(1-cut),fc='#EBF6F3',ec='none',zorder=0))
    ax.axvline(cut[0],color=GRAY,ls=':',lw=.8); ax.axhline(cut[1],color=GRAY,ls=':',lw=.8)
    for xy,m,c,label in [(present[correct],'o',TEAL,'Intact hit'),
                          (present[~correct],'x',AMBER,'Intact error'),
                          (removed,'+',RED,'Truth removed')]:
        ax.scatter(*xy.T,s=9,marker=m,c=c,lw=.65,alpha=.73,label=label)
    ax.set(xlim=(-.025,1.025),ylim=(-.035,1.035),xticks=[0,.5,1],yticks=[0,.5,1],
           xlabel='Entropy confidence percentile',ylabel='Raw top logit percentile')
    fig.text(.113,crop(.300),f'Fold {fold_audit["fold"]}   |   {fold_audit["synthetic_missing_fraction"]:.0%} missing-pool mass',fontsize=7)
    ax.legend(loc='upper left',bbox_to_anchor=(-.095,-.36),ncol=3,fontsize=6.1,handlelength=.7,
              handletextpad=.2,columnspacing=.55,borderaxespad=0)
    ax = fig.add_axes([.65,crop(.102),.305,crop(.176)])
    effect = [dec_delta(VB,WIN),replay_delta(VB,'E2E-TriLogitSum')]
    for j,(metric,color) in enumerate(zip(effect,(TEAL,RED))):
        v = 100*value(metric)
        ax.barh(j,v,height=.38,color=color,alpha=.8)
        error_point(ax,j,metric,INK)
        ax.text(v+(.38 if v>0 else -.38),j+.28,f'{v:+.2f}',ha='left' if v>0 else 'right',va='center',fontsize=6.9)
    ax.axvline(0,color=GRAY,lw=.7)
    ax.set(yticks=[0,1],yticklabels=['Decoupled\nvs. normalized','Online E2E\nvs. random'],ylim=(1.55,-.50),
           xlabel='Micro AURC change (pp)',xlim=(-8.95,5.65),xticks=[-8,-4,0,4])
    fig.text(.649,crop(.300),'35% missing-pool mass',fontsize=7)
    grid(ax,'x')
    return fig,{'spectrum_sha256':digest,'lmdb_key':key,'query_id':rows[truth]['query_id'],
                'winner_ids':[rows[i]['candidate_id'] for i in winners],'fold':fold_audit,
                'effects':effect}


def fusion():
    fig = figure(12.0)
    panel(fig,.025,.978,'a','Agreement and rescue quadrants')
    panel(fig,.51,.978,'b','Incremental Top-1 contrasts')
    fs = d.panel(d.A)['fusion']['quadrants']
    vb = d.panel(d.B)['ranking']['quadrants']
    cases = [('SDBS\nShared',fs['MMM'],False,True),('VB-Mols\nShared',vb[d.R],False,False),
             ('VB-Mols\nIndependent',vb['Indep-Raman'],True,False),('SDBS\nIndependent',fs['independent'],True,True)]
    rows = (d.J,d.LOG,d.TRI,d.NORM)
    titles = ('Both hit | flips','Both miss | rescues','Raman hit | correct','IR hit | correct')
    qdata = {}
    for i,(q,title) in enumerate(zip(('R1_I1','R0_I0','R1_I0','R0_I1'),titles)):
        ax = fig.add_axes([.110,.682-.202*i,.36,.143]); ax.axis('off')
        ax.set(xlim=(-.5,3.5),ylim=(3.62,-.65))
        ax.set_title(title,loc='left',pad=3,fontsize=7.1)
        qdata[q] = {}
        for col,(name,ref,independent,sdbs) in enumerate(cases):
            if i==0:
                ax.text(col,-2.55,name,ha='center',va='center',fontsize=5.35,weight='bold')
            for row,m in enumerate(rows):
                if col==0:
                    ax.text(-.54,row,('Joint','LogitSum','Tri','Tri-Norm')[row],ha='right',va='center',fontsize=6.8)
                name_m = 'Indep-'+m if independent and m!=d.J else m
                if sdbs:
                    n,hit = ref[name_m][q]['n'],ref[name_m][q]['correct']
                else:
                    n,hit = ref[q]['queries'],ref[q]['methods'][name_m]['correct']
                count = n-hit if i==0 else hit
                shade = (('#F8E4E7' if count else '#EDF7F4') if i==0 else ('#D9EFEB' if count/n>.5 else '#F0F5F7'))
                ax.add_patch(Rectangle((col-.47,row-.33),.94,.66,fc=shade,ec='none'))
                ax.text(col,row,f'{count:,}/{n:,}',ha='center',va='center',fontsize=5.85,
                        weight='bold' if i==0 and row in (0,2) else 'normal')
                qdata[q].setdefault(name.replace('\n',' '),{})[m]=[count,n]
    ax = fig.add_axes([.70,.21,.265,.609])
    axes_labels = ['Tri − LogitSum','Indep-Tri −\nIndep-LogitSum','Indep-Tri − Tri',
                   'Shared stack − Tri','Indep. stack −\nIndep-Tri']
    forest = {}
    for j, p in enumerate(PANELS):
        items = [increments(p,m,r)['top1'] for m,r in CONTRASTS]
        items += [stack(p,f)['comparisons'][m]['paired_delta']['top1'] for f,m in zip(STACKS,(d.TRI,d.IT))]
        for i,item in enumerate(items):
            error_point(ax,i,item,PANEL_COLS[j],('o','D')[j],(.14,-.14)[j])
        forest[p] = items
    ax.axvline(0,color=GRAY,ls='--',lw=.7)
    ax.set(yticks=range(len(axes_labels)),yticklabels=axes_labels,ylim=(4.65,-.65),xlabel='Paired Micro Top-1 change (pp)')
    ax.tick_params(axis='y',length=0,labelsize=6.45)
    grid(ax,'x')
    ax.legend(handles=[Line2D([],[],marker=m,ls='',color=c,label=p) for p,c,m in zip(PANELS,PANEL_COLS,('o','D'))],
              loc='lower center',bbox_to_anchor=(.28,1.055),ncol=2,handlelength=.7)
    fig.text(.52,.102,'Same passes for the checkpoint and stacking contrasts.',fontsize=6.5,color=GRAY)
    return fig,{'quadrants':qdata,'paired':forest}


def decoupling():
    fig = figure(15)
    panel(fig,.028,.981,'a','Three signals, two decision tasks')
    panel(fig,.028,.639,'b','Ranking and abstention crossed')
    panel(fig,.028,.269,'c','Held-out risk at fixed cutoffs')
    display_metrics = [(CLOSED,'AURC','Closed-set AURC (%)'),(INTACT,'AUROC','Missing-library AUROC (%)'),
                       (INTACT,'FPR@95%TPR','FPR at 95% TPR (%)')]
    signals = {}
    for i,(mode,metric,title) in enumerate(display_metrics):
        ax = fig.add_axes([.092+.307*i,.722,.264,.155])
        ax.set_title(title,fontsize=7.1,pad=4)
        for j,p in enumerate(PANELS):
            for k,(s,color) in enumerate(zip(SIGNALS,SIG_COLS)):
                xx = j+(k-1)*.19
                m = discriminator(p,mode,s)[metric]
                y = 100*value(m)
                ax.bar(xx,y,.164,color=color,alpha=.84)
                signals[f'{p}/{metric}/{s}']={'intact':y}
                if mode == INTACT:
                    matched = 100*value(discriminator(p,MATCHED,s)[metric])
                    ax.plot(xx,matched,'o',mfc='white',mec=INK,mew=.7,ms=2.9,zorder=5)
                    signals[f'{p}/{metric}/{s}']['matched'] = matched
        ax.set(xlim=(-.52,1.52),xticks=[0,1],xticklabels=list(PANELS),ylim=(0,103) if mode==INTACT else None)
        ax.tick_params(axis='x',length=0)
        grid(ax)
    handles = [Line2D([],[],ls='',marker='s',color=c,label=SIGNAL_SHORT[k]) for k,c in zip(SIGNALS,SIG_COLS)]
    handles += [Line2D([],[],ls='',marker='o',mfc='white',mec=INK,color=INK,label='Matched size K−1')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,.959),ncol=4,handlelength=1,handletextpad=.35)
    profiles = (NORM,REV,WIN,MAX,MIX,RAW)
    styles = ((RED,'s','-'),(AMBER,'v','--'),(TEAL,'o','-'),(BLUE,'x',':'),('#7966A9','D','-.'),(GRAY,None,'--'))
    curves = {}
    for j,p in enumerate(PANELS):
        ax = fig.add_axes([.118+.453*j,.348,.376,.183])
        ax.set_title(p,loc='left',pad=3)
        for c,(col,m,ls) in zip(profiles,styles):
            ys = [100*(value(area(p,c,pi))-value(area(p,RAW,pi))) for pi in d.PIS[1:]]
            ax.plot([20,35,50],ys,color=col,marker=m,ls=ls,ms=3.8,lw=1,label=CELL_SHORT[c])
            curves[f'{p}/{c}'] = ys
        if p == VB:
            ax.annotate('Norm./norm. ≈ Raw/norm.', xy=(35,curves[f'{p}/{NORM}'][1]),
                        xytext=(22,3.35),fontsize=6.3,color=INK,
                        arrowprops={'arrowstyle':'-', 'color':GRAY, 'lw':.6})
        ax.set(xticks=[20,35,50],xlabel='Missing-pool mass (%)',ylabel='Micro ΔAURC vs. raw (pp)' if j==0 else '')
        grid(ax)
    handles,labels = ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.54,.608),ncol=3,fontsize=6.65,
               handlelength=1.55,columnspacing=1,handletextpad=.4, borderaxespad=0)
    ax = fig.add_axes([.115,.067,.82,.144])
    fit = C1[VB][d.TRI]['deployments']
    attained = {}
    for j,pi in enumerate(d.PIS[1:]):
        z = fit[pi]['cells'][RAW]['operating_points'][GATE]
        for i,(target,color) in enumerate(zip((10,5),(NAVY,TEAL))):
            row = z[f'risk_le_{target:02}']
            x = j+(i-.5)*.30
            folds = [100*f['Micro']['risk'] for f in row['per_fold'] if f['Micro']['risk'] is not None]
            count = row['folds_met']['Micro']
            ax.bar(x,100*value(row['risk']),.25,color=color,alpha=.25)
            ax.scatter(x+np.linspace(-.066,.066,len(folds)),folds,s=10,color=color,zorder=4)
            ax.plot([x-.125,x+.125],[target,target],ls='--',lw=.85,color=color)
            ax.text(x,max(folds)+.56,f'{count}/{len(row["per_fold"])}',ha='center',fontsize=6.8,color=color)
            attained[f'{pi}/{target}'] = row
    ax.set(xticks=range(3),xticklabels=['20% missing','35% missing','50% missing'],ylabel='VB-Mols Micro risk (%)',ylim=(0,17.2),xlim=(-.52,2.52))
    grid(ax)
    fig.legend(handles=[Line2D([],[],color=c,marker='o',ls='--',label=f'{n}% target') for c,n in zip((NAVY,TEAL),(10,5))],
               loc='upper right',bbox_to_anchor=(.94,.27),fontsize=6.5,ncol=2,handlelength=1.5,borderaxespad=0)
    return fig,{'signal_metrics':signals,'curve_changes':curves,'attainment':attained}


def retrospective(ax,p):
    ir = d.panel(UPSTREAM[p])['selective_ir']
    audit = {}
    engines = [(d.J,NAVY,'Joint MMM')]
    if p == VB:
        engines.append((d.IT,AMBER,'Indep-Tri'))
    for m,color,short in engines:
        records = [x[m]['norm_entropy'] for x in ir['fixed_policies'].values()]
        x = [0]+[100*value(r['measurement_rate']) for r in records]
        for k,ls,marker,name in (('Top1','-','o','entropy'),('random_expected_Top1','--',None,'random')):
            y = [100*value(records[0]['Raman_top1'])]+[100*value(r[k]) for r in records]
            ax.plot(x,y,ls=ls,marker=marker,color=color,lw=1.05,ms=3,label=short+' '+name)
            audit[f'{m}/{name}']=[x,y]
    if p==SDBS:
        ad = ir['adaptive_policy']['0.3']
        ax.plot(100*value(ad['measurement_rate']),100*value(ad['Top1']),'D',mfc='white',mec=RED,ms=4.6,
                label='OOF Hybrid',zorder=5)
        audit['OOF Hybrid']=ad
    ax.set(xlim=(-4,104),xticks=[0,25,50,75,100],ylabel='Micro Top-1 (%)')
    ax.set_title(p,loc='left',pad=2)
    grid(ax)
    return audit


def selective():
    fig = figure(14.1)
    panel(fig,.029,.982,'a','Closed-set budget replay')
    panel(fig,.54,.982,'b','Post-hoc envelope across\nengines & thresholds')
    panel(fig,.029,.444,'c','Online end-to-end mixed replay')
    audit = {}
    for i,p in enumerate(PANELS):
        bounds = [.118,.724,.357,.140] if i==0 else [.118,.556,.357,.134]
        ax = fig.add_axes(bounds)
        audit[p] = retrospective(ax,p)
        if i==0:
            s_handles, s_labels = ax.get_legend_handles_labels()
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel('Queries receiving IR (%)')
            handles, labels = ax.get_legend_handles_labels()
            fig.legend([*handles,s_handles[-1]],[*labels,s_labels[-1]],loc='upper left',
                       bbox_to_anchor=(.038,.953),ncol=3,fontsize=5.95,handlelength=1.4,
                       handletextpad=.32,columnspacing=.6,borderaxespad=0)
    ax = fig.add_axes([.616,.556,.351,.344])
    ax.set_title('SDBS-259',loc='left',pad=3)
    stage = d.panel(d.A)['selective_ir']['two_stage']
    pts = stage['points']
    envelope = {}
    for budget,col,ls in [(0,GRAY,'--'),(.3,AMBER,'-'),(1,NAVY,'-.')]:
        keep = []
        last = -1
        for row in sorted((p for p in pts if p['budget']==budget),
                          key=lambda p:(-value(p['coverage']),-value(p['precision']))):
            if value(row['precision'])>last:
                keep.append(row)
                last = value(row['precision'])
        keep.reverse()
        envelope[str(budget)] = keep
        ax.step([100*value(p['coverage']) for p in keep],[100*value(p['precision']) for p in keep],where='pre',
                lw=1.1,color=col,ls=ls,label=f'{budget:.0%} IR')
    for name,method,target,m,color in (('Fixed Joint MMM',d.J,.3,'s',TEAL),
                                      ('OOF Hybrid','Confidence-Gated Hybrid (OOF)',.5,'D',RED)):
        point = next(p for p in pts if p['budget']==.3 and p['engine']==method and p['training_target']==target)
        ax.plot(100*value(point['coverage']),100*value(point['precision']),marker=m,ls='',mfc='white',mec=color,ms=5,zorder=5,
                label=name)
        envelope[name]=point
    ax.set(xlim=(0,104),ylim=(60,103),xlabel='Realized coverage (%)',ylabel='Micro precision (%)')
    ax.legend(fontsize=6.25,loc='lower left',labelspacing=.3,handlelength=1.7,ncol=1)
    grid(ax)
    effects = {}
    for j,p in enumerate(PANELS):
        ax = fig.add_axes([.118+.444*j,.098,.40,.235])
        ax.set_title(p,loc='left',pad=4)
        for i,(policy,rule,label,color) in enumerate((
                (RANDOM,'Branch-ECDF','Random branch ECDF',BLUE),
                (ONLINE,'Branch-ECDF','Online branch ECDF',RED),
                (ONLINE,'Branch-Aware Logistic','Online logistic',TEAL))):
            x = np.arange(len(ENGINES))+(i-1)*.24
            results = [fixed_route(p,e)['policies'][policy] for e in ENGINES]
            y = [100*value(r['curves'][rule]['AURC']) for r in results]
            ax.bar(x,y,.21,color=color,alpha=.87,label=label)
            effects[f'{p}/{policy}/{rule}']={'aurc':y,'spend':[100*value(r['mixed_IR_rate']) for r in results]}
            if policy == ONLINE and rule == 'Branch-ECDF':
                for xx,yy,r in zip(x,y,results):
                    ax.text(xx,yy+.77,f'{100*value(r["mixed_IR_rate"]):.1f}%',ha='center',va='bottom',color=RED,fontsize=6.45)
        ax.set(xticks=range(len(ENGINES)),xticklabels=['Tri','Joint MMM','Indep-Tri'],
               xlim=(-.47,2.48),ylim=(0,42 if j==0 else 25),
               ylabel='Micro AURC (%)' if j==0 else '')
        grid(ax)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.54,.400),ncol=4,
               fontsize=6.45,handlelength=1.4,columnspacing=.8,borderaxespad=0)
    fig.text(.12,.032,'35% missing-pool mass  |  Red labels show realized mixed IR spend',fontsize=7,color=GRAY)
    return fig,{'budget':audit,'envelope':envelope,'mixed':effects}


def stress():
    fig = figure(10.0)
    panel(fig,.025,.975,'a','API × NIST compound ranks')
    panel(fig,.534,.975,'b','Raw winner-score distributions')
    api,eth = d.external_rows(d.API),d.external_rows(d.ETH)
    active = (d.R,d.I,d.J,d.TRI)
    ax = fig.add_axes([.102,.237,.37,.497])
    ax.set(yscale='log',ylim=(59,.78),yticks=[1,2,5,10,20,50],xlim=(-.15,3.15),
           xticks=range(4),xticklabels=['Raman','IR','Joint MMM','Tri'],ylabel='True connectivity rank')
    ax.set_yticklabels([1,2,5,10,20,50])
    ax.minorticks_off()
    grid(ax)
    focus = {'Propyl acetate':(RED,'o','-'),'Benzaldehyde':(NAVY,'s','--'),
             'N,N-Dimethylformamide':(TEAL,'^','-.'),'2,2-Dimethoxypropane':(AMBER,'D',':')}
    cases = {}
    for row,entry in api:
        ax.plot(range(4),[row['ranks'][m] for m in active],c='#B4BFCB',lw=.55,alpha=.62,zorder=1)
        if entry['name'] in focus:
            color,mark,ls = focus[entry['name']]
            ranks = [row['ranks'][m] for m in active]
            ax.plot(range(4),ranks,c=color,ls=ls,marker=mark,lw=1.15,ms=3.3,zorder=4)
            cases[entry['name']] = ranks
    handles = [Line2D([],[],c=c,marker=m,ls=ls,ms=3,label=k.replace('N,N-Dimethylformamide','Dimethylformamide'))
               for k,(c,m,ls) in focus.items()]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.027,.172),ncol=2,fontsize=6.4,
               handlelength=1.35,columnspacing=.65,handletextpad=.4,borderaxespad=0)
    n,overlap,train,unseen = exposure()
    fig.text(.03,.882,f'{overlap}/{n} SDBS overlap; {train}/{n} ViBench train IR',weight='bold',fontsize=7.1)
    sd = C1[d.API]
    losses = len(sd['raw_hit_to_norm_miss'])
    fig.text(.03,.801,f'{losses} raw-hit → normalized-miss cases: Joint has smallest SD in {sd["joint_smallest_sd_in_loss_cases"]}/{losses}\n'
                      f'Dropping normalized Joint restores {sd["remove_normalized_joint_restores_truth_in_loss_cases"]}/{losses}',
             fontsize=6.2,linespacing=1.33)
    fig.text(.10,.048,'Gray lines: remaining compounds',fontsize=6.4,color=GRAY)
    base={m:defaultdict(list) for m in (d.J,d.TRI)}
    with (d.ROOT/d.SCORES).open(newline='',encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            joint=float(row['joint_logit'])
            base[d.J][row['query_id']].append(joint)
            base[d.TRI][row['query_id']].append(joint+float(row['raman_logit'])+float(row['ir_logit']))
    domains = (SDBS,d.API,d.ETH)
    summaries = {}
    for i,m in enumerate(base):
        ax = fig.add_axes([.616,.555-.391*i,.343,.241])
        arrays = [[max(v) for v in base[m].values()],
                  *[[row['confidence'][m]['present']['top_logit'] for row,_ in pairs] for pairs in (api,eth)]]
        for vals,label,(color,ls) in zip(arrays,domains,((NAVY,'-'),(TEAL,'-.'),(RED,'--'))):
            x = np.sort(vals)
            ax.step(np.r_[x[0],x],np.r_[0,np.arange(1,len(x)+1)/len(x)],where='post',lw=1.1,
                    color=color,ls=ls,label=label)
        k = ks_2samp(arrays[0],arrays[2]).statistic
        expected = d.read(d.C)['panels'][d.ETH]['rejection'][m]['top_logit']['present_domain_KS_D']
        assert np.isclose(k,expected)
        ax.set_title(f'{m}  |  ETH vs. SDBS KS D = {k:.3f}',loc='left',pad=3,fontsize=7)
        ax.set(yticks=[0,.5,1],ylim=(-.025,1.025),ylabel='ECDF')
        if i==0:
            h,l=ax.get_legend_handles_labels()
            fig.legend(h,l,loc='upper left',bbox_to_anchor=(.55,.913),ncol=3,fontsize=6.4,handlelength=1.5,
                       columnspacing=.65,handletextpad=.38,borderaxespad=0)
        else: ax.set_xlabel('Raw winner logit')
        grid(ax)
        summaries[m]={'scores':dict(zip(domains,arrays)),'KS_ETH_vs_SDBS':k}
    return fig,{'cases':cases,'exposure':{'overlap':overlap,'train':train,'n':n,'SDBS_unseen':unseen},
                'channel_sd':sd,'ECDF':summaries}


BUILDERS = {
    'fig1_hero':hero, 'fig2_fusion_mechanism':fusion, 'fig3_decoupling_dualaxis':decoupling,
    'fig4_selective_ir_pareto':selective, 'fig5_external_stress':stress,
}


def main():
    audit = {}
    for name,builder in BUILDERS.items():
        fig, record = builder()
        print(name,flush=True)
        save(fig,OUT,name)
        audit[name] = record
    d.write_json(OUT/'figure_data_audit.json',audit)


if __name__ == '__main__':
    main()
