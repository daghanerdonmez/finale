"""Readable plots and report for the fixed-setting batch experiment."""
import csv
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

from .run_clear_comparison import OUT,FAMILIES,read_rows,MODELS

LABELS={'ktree2':'2-tree','ktree4':'4-tree','grid_narrow':'Grid: 2 rows','grid_strip4':'Grid: 4 rows',
        'grid_square':'Square grid','regular3':'3-regular','regular4':'4-regular',
        'er_sparse':'Random: m = 2n','er_dense':'Random: density 0.3','tree':'Tree control',
        'complete':'Complete control','steinlib_B':'SteinLib B'}
COLORS={'fowler':'#92989e','chordal':'#087f96'}
QUALITY_LABELS=['Optimal','Above optimum by ≤5%','5–20% above optimum','More than 20% above','No valid tree']
QUALITY_COLORS=['#217c57','#91c785','#f4d06f','#df8b52','#7b7e87']


def save(fig,name):
    for ext in ('png','svg'):
        fig.savefig(OUT/(name+'.'+ext),dpi=180,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def csv_file(name,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)


def category(row):
    if row['best_feasible_cost'] is None:return 4
    gap=row['best_gap_percent']
    if abs(gap)<1e-7:return 0
    if gap<=5+1e-7:return 1
    if gap<=20+1e-7:return 2
    return 3


def optimum_plot(main):
    fig,axes=plt.subplots(1,2,figsize=(12.8,6),layout='constrained')
    for ax,model in zip(axes,MODELS):
        values=np.full((len(FAMILIES),3),np.nan)
        counts={}
        for i,family in enumerate(FAMILIES):
            for j,n in enumerate((12,20,32)):
                a=[r for r in main if r['family']==family and r['requested_n']==n and r['model']==model]
                if a:
                    wins=sum(r['optimum_found'] for r in a)
                    values[i,j]=100*wins/len(a);counts[i,j]=(wins,len(a))
        im=ax.imshow(values,vmin=0,vmax=100,cmap='Blues',aspect='auto')
        for (i,j),(wins,total) in counts.items():
            ax.text(j,i,f'{wins}/{total}',ha='center',va='center',fontsize=11,
                    color='white' if values[i,j]>=55 else '#18232a')
        ax.set_xticks([0,1,2],['≈12 vertices','≈20 vertices','≈32 vertices'])
        ax.set_yticks(range(len(FAMILIES)),[LABELS[f] for f in FAMILIES])
        ax.set_title(model.capitalize(),fontweight='bold',pad=12)
        ax.set_xticks(np.arange(-.5,3,1),minor=True);ax.set_yticks(np.arange(-.5,len(FAMILIES),1),minor=True)
        ax.grid(which='minor',color='white',linewidth=2);ax.tick_params(which='minor',bottom=False,left=False)
    cb=fig.colorbar(im,ax=axes,shrink=.75,pad=.03)
    cb.set_label('Batches that found an optimal tree (%)')
    fig.suptitle('Did the batch find the optimum?\n100 reads × 5,000 sweeps; 5 instances × 3 repeats per cell',fontsize=15)
    save(fig,'01_optimum_found')


def feasibility_summary(main):
    rows=[]
    for family in FAMILIES:
        for n in (12,20,32):
            for model in MODELS:
                a=[r for r in main if r['family']==family and r['requested_n']==n and r['model']==model]
                if not a:continue
                reads=[read for r in a for read in r['reads'] if read['within_budget']]
                feasible=sum(read['feasible'] for read in reads)
                batches=sum(any(read['feasible'] and read['within_budget'] for read in r['reads']) for r in a)
                rows.append(dict(family=family,requested_n=n,model=model,
                                 feasible_reads=feasible,total_reads=len(reads),
                                 feasible_read_percent=100*feasible/len(reads),
                                 feasible_batches=batches,total_batches=len(a),
                                 feasible_batch_percent=100*batches/len(a)))
    return rows


def feasibility_plots(summary):
    lookup={(r['family'],r['requested_n'],r['model']):r for r in summary}
    for unit,name in [('read','08_feasible_reads'),('batch','08b_feasible_batches')]:
        plural='reads' if unit=='read' else 'batches'
        fig,axes=plt.subplots(1,2,figsize=(12.8,6.2),layout='constrained')
        for ax,model in zip(axes,MODELS):
            values=np.full((len(FAMILIES),3),np.nan)
            counts={}
            for i,family in enumerate(FAMILIES):
                for j,n in enumerate((12,20,32)):
                    row=lookup.get((family,n,model))
                    if row is None:continue
                    values[i,j]=row[f'feasible_{unit}_percent']
                    counts[i,j]=(row[f'feasible_{plural}'],row[f'total_{plural}'])
            im=ax.imshow(values,vmin=0,vmax=100,cmap='Blues',aspect='auto')
            for (i,j),(feasible,total) in counts.items():
                label=f'{values[i,j]:.1f}%' if unit=='read' else f'{feasible}/{total}'
                ax.text(j,i,label,ha='center',va='center',fontsize=11,
                        color='white' if values[i,j]>=55 else '#18232a')
            ax.set_xticks([0,1,2],['≈12 vertices','≈20 vertices','≈32 vertices'])
            ax.set_yticks(range(len(FAMILIES)),[LABELS[f] for f in FAMILIES])
            ax.set_title(model.capitalize(),fontweight='bold',pad=12)
            ax.set_xticks(np.arange(-.5,3,1),minor=True)
            ax.set_yticks(np.arange(-.5,len(FAMILIES),1),minor=True)
            ax.grid(which='minor',color='white',linewidth=2)
            ax.tick_params(which='minor',bottom=False,left=False)
        cb=fig.colorbar(im,ax=axes,shrink=.75,pad=.03)
        cb.set_label('Reads returning a valid tree (%)' if unit=='read'
                     else 'Batches finding at least one valid tree (%)')
        title=('How often does one SA read return a valid tree?\n'
               '5,000 sweeps/read; 1,500 reads per cell (5 instances × 3 batches × 100 reads)'
               if unit=='read' else
               'Did a batch find at least one valid tree?\n'
               '100 reads × 5,000 sweeps; 5 instances × 3 repeats per cell')
        fig.suptitle(title,fontsize=14)
        save(fig,name)


def side_by_side_plots(main,feasibility):
    lookup={(r['family'],r['requested_n'],r['model']):dict(r) for r in feasibility}
    for key,row in lookup.items():
        a=[r for r in main if (r['family'],r['requested_n'],r['model'])==key]
        row['optimal_batches']=sum(r['optimum_found'] for r in a)
    specs=[('optimal_batches','total_batches','01b_optimum_found_bars',
            'How often did a batch find the optimum?',
            '100 reads × 5,000 sweeps; 15 batches per model and graph family',
            'Batches finding the optimum (%)'),
           ('feasible_reads','total_reads','08c_feasible_reads_bars',
            'How often did an individual read return a valid tree?',
            '5,000 sweeps/read; 1,500 reads per model and graph family at each size',
            'Reads returning a feasible tree (%)'),
           ('feasible_batches','total_batches','08d_feasible_batches_bars',
            'How often did a batch find at least one valid tree?',
            '100 reads × 5,000 sweeps; 15 batches per model and graph family',
            'Batches finding a feasible tree (%)')]
    y=np.arange(len(FAMILIES))
    for numerator,denominator,name,title,subtitle,xlabel in specs:
        fig,axes=plt.subplots(1,3,figsize=(16,6.8),sharey=True,layout='constrained')
        for ax,n in zip(axes,(12,20,32)):
            for model,offset in [('fowler',-.19),('chordal',.19)]:
                values=[];labels=[]
                for family in FAMILIES:
                    row=lookup.get((family,n,model))
                    if row is None:
                        values.append(np.nan);labels.append('')
                        continue
                    value=100*row[numerator]/row[denominator]
                    values.append(value)
                    labels.append(f'{value:.1f}%' if numerator=='feasible_reads'
                                  else f'{row[numerator]}/{row[denominator]}')
                ax.barh(y+offset,values,height=.35,color=COLORS[model])
                for i,(value,label) in enumerate(zip(values,labels)):
                    if np.isfinite(value):
                        ax.text(value+1.2,y[i]+offset,label,va='center',fontsize=8)
            ax.set_title(f'≈{n} vertices',fontweight='bold',fontsize=12,pad=10)
            ax.set_xlim(0,116);ax.set_xticks([0,25,50,75,100])
            ax.set_xlabel(xlabel,fontsize=10)
            ax.set_yticks(y)
            ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
        axes[0].set_yticklabels([LABELS[f] for f in FAMILIES],fontsize=10)
        axes[0].invert_yaxis()
        fig.suptitle(title+'\n'+subtitle,fontsize=15)
        fig.legend(handles=[Patch(color=COLORS[m],label=m.capitalize()) for m in MODELS],
                   loc='lower center',bbox_to_anchor=(.5,-.07),ncol=2,frameon=False,fontsize=11)
        save(fig,name)


def quality_plot(main):
    fig,axes=plt.subplots(1,2,figsize=(12.8,6.2),layout='constrained')
    for ax,model in zip(axes,MODELS):
        for i,family in enumerate(FAMILIES):
            a=[r for r in main if r['family']==family and r['requested_n']==32 and r['model']==model]
            if not a:continue
            left=0
            for k in range(5):
                number=sum(category(r)==k for r in a);width=100*number/len(a)
                ax.barh(i,width,left=left,color=QUALITY_COLORS[k],height=.7)
                if width>=12:ax.text(left+width/2,i,f'{number}/{len(a)}',ha='center',va='center',fontsize=8,
                                    color='white' if k in (0,4) else '#20272c')
                left+=width
        ax.set_yticks(range(len(FAMILIES)),[LABELS[f] for f in FAMILIES],fontsize=9);ax.invert_yaxis()
        ax.set_xlim(0,100);ax.set_xlabel('Percentage of 100-read batches');ax.set_title(model.capitalize(),fontweight='bold')
    fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(QUALITY_COLORS,QUALITY_LABELS)],
               loc='lower center',bbox_to_anchor=(.5,-.12),ncol=3,fontsize=9,frameon=False)
    fig.suptitle('How good was the best tree in each batch?\nLargest synthetic instances: ≈32 vertices; all batches are included',fontsize=15)
    save(fig,'02_solution_quality')


def size_plots(size):
    families=FAMILIES+('tree','complete')
    fig,axes=plt.subplots(1,2,figsize=(12.8,6.7),layout='constrained')
    for ax,field,title in zip(axes,['variables','couplings'],['Binary variables','Quadratic couplings']):
        values=[]
        for family in families:
            a=[r for r in size if r['family']==family and r['requested_n']==160]
            values.append(np.mean([100*(1-r['chordal_'+field]/r['fowler_'+field]) for r in a]) if a else np.nan)
        ax.barh(range(len(families)),values,color=COLORS['chordal'],height=.65)
        ax.set_yticks(range(len(families)),[LABELS[f] for f in families]);ax.invert_yaxis()
        for i,value in enumerate(values):
            if np.isfinite(value):ax.text(value+1.3 if value<92 else value-1.5,i,f'{value:.1f}%',va='center',ha='left' if value<92 else 'right',fontsize=9,
                                          color='black' if value<92 else 'white')
        ax.set_xlim(0,104);ax.set_xlabel('Reduction relative to Fowler (%)');ax.set_title(title)
        ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('How much smaller is the chordal model?\n≈160 vertices; all variables and nonzero couplings counted',fontsize=15)
    save(fig,'03_model_size')
    fig,axes=plt.subplots(1,2,figsize=(12.8,4.8),layout='constrained')
    for family in ('ktree2','grid_square','regular4','er_dense'):
        for ax,field in zip(axes,('variables','couplings')):
            values=[]
            for n in (20,40,80,160):
                a=[r for r in size if r['family']==family and r['requested_n']==n]
                values.append(np.mean([100*(1-r['chordal_'+field]/r['fowler_'+field]) for r in a]) if a else np.nan)
            ax.plot([20,40,80,160],values,marker='o',label=LABELS[family])
            ax.set_xticks([20,40,80,160]);ax.set_xlabel('Requested number of vertices')
            ax.set_ylabel('Reduction relative to Fowler (%)');ax.set_ylim(0,104);ax.grid(alpha=.2)
    axes[0].set_title('Binary variables');axes[1].set_title('Quadratic couplings')
    axes[1].legend(loc='center left',bbox_to_anchor=(1,.5))
    fig.suptitle('Does the reduction grow with graph size? Four representative structures',fontsize=14)
    save(fig,'03b_size_growth')


def runtime_plot(main):
    fig,ax=plt.subplots(figsize=(11.8,6.6),layout='constrained')
    y=np.arange(len(FAMILIES))
    for model,offset in (('fowler',-.2),('chordal',.2)):
        values=[np.median([r['batch_seconds'] for r in main if r['family']==f and r['requested_n']==32 and r['model']==model]) for f in FAMILIES]
        ax.barh(y+offset,values,height=.37,color=COLORS[model],label=model.capitalize())
        for i,v in enumerate(values):ax.text(v+.03,y[i]+offset,f'{v:.2f}s',va='center',fontsize=9)
    ax.set_yticks(y,[LABELS[f] for f in FAMILIES]);ax.invert_yaxis()
    ax.set_xlim(right=ax.get_xlim()[1]*1.15);ax.set_xlabel('Median seconds for a batch of 100 reads')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=2,frameon=False)
    ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    ax.set_title('How long do the same 100 attempts take?\n≈32 vertices; 5,000 sweeps/read; 3 instances per family; serial timing',fontsize=15,pad=15)
    save(fig,'04_runtime')


def time_plot(rows):
    fig,ax=plt.subplots(figsize=(11.8,6.6),layout='constrained')
    y=np.arange(len(FAMILIES))
    for model,offset in (('fowler',-.2),('chordal',.2)):
        values=[];numbers=[]
        for family in FAMILIES:
            a=[r for r in rows if r['family']==family and r['model']==model]
            win=sum(r['optimum_found'] for r in a)
            values.append(100*win/len(a) if a else 0);numbers.append((win,len(a)))
        ax.barh(y+offset,values,height=.37,color=COLORS[model],label=model.capitalize())
        for i,(win,total) in enumerate(numbers):ax.text(values[i]+1,y[i]+offset,f'{win}/{total}',va='center',fontsize=9)
    ax.set_yticks(y,[LABELS[f] for f in FAMILIES]);ax.invert_yaxis();ax.set_xlim(0,112)
    ax.set_xlabel('Instances solved optimally within 2 seconds (%)')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=2,frameon=False)
    ax.set_title('Which instances were solved within 2 seconds?\n≈20 vertices; 5 instances/family; 5,000 sweeps/read; late results excluded',fontsize=15,pad=15)
    ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    save(fig,'05_equal_time')


def variation_plot(rows):
    families=('grid_square','regular4','er_dense')
    fig,axes=plt.subplots(1,3,figsize=(13.5,4.6),layout='constrained')
    for ax,family in zip(axes,families):
        for model,offset in (('fowler',-.19),('chordal',.19)):
            values=[];counts=[]
            for fraction in (.1,.3,.6):
                a=[r for r in rows if r['family']==family and r['model']==model and r['terminal_fraction_requested']==fraction
                   and r['placement']=='uniform' and r['costs']=='random']
                win=sum(r['optimum_found'] for r in a);values.append(100*win/len(a) if a else 0)
                counts.append((win,len(a)))
            ax.bar(np.arange(3)+offset,values,width=.36,color=COLORS[model],label=model.capitalize())
            for i,(win,total) in enumerate(counts):ax.text(i+offset,values[i]+2,f'{win}/{total}',ha='center',fontsize=8)
        ax.set_xticks([0,1,2],['3 terminals','6 terminals','12 terminals'])
        ax.tick_params(axis='x',rotation=20);ax.set_ylim(0,115);ax.set_title(LABELS[family])
        ax.set_ylabel('Batches that found the optimum (%)');ax.grid(axis='y',alpha=.15)
    fig.legend(handles=[Patch(color=COLORS[m],label=m.capitalize()) for m in MODELS],
               loc='lower center',bbox_to_anchor=(.5,-.13),ncol=2,frameon=False)
    fig.suptitle('Does the number of terminals change the outcome?\n20 vertices, random weights, uniform terminal placement; 3 instances per cell',fontsize=14)
    save(fig,'06_terminal_counts')
    fig,axes=plt.subplots(2,3,figsize=(13.5,7.3),layout='constrained')
    for column,family in enumerate(families):
        for line,factor,levels,texts in [(0,'costs',('random','unit'),('Random 1–10','All costs = 1')),
                                       (1,'placement',('uniform','clustered'),('Uniform','Clustered'))]:
            ax=axes[line,column]
            for model,offset in (('fowler',-.19),('chordal',.19)):
                values=[];numbers=[]
                for value in levels:
                    a=[r for r in rows if r['family']==family and r['model']==model and r['terminal_fraction_requested']==.3
                       and r[factor]==value and (r['placement']=='uniform' if factor=='costs' else r['costs']=='random')]
                    win=sum(r['optimum_found'] for r in a);values.append(100*win/len(a) if a else 0);numbers.append((win,len(a)))
                ax.bar(np.arange(2)+offset,values,width=.36,color=COLORS[model],label=model.capitalize())
                for i,(win,total) in enumerate(numbers):ax.text(i+offset,values[i]+2,f'{win}/{total}',ha='center',fontsize=8)
            ax.set_xticks([0,1],texts);ax.set_ylim(0,115);ax.set_title(LABELS[family])
            ax.set_ylabel('Batches finding the optimum (%)');ax.grid(axis='y',alpha=.15)
    fig.suptitle('Do edge costs and terminal placement change the outcome?\n20 vertices, 6 terminals, 3 matched instances per setting',fontsize=14)
    fig.legend(handles=[Patch(color=COLORS[m],label=m.capitalize()) for m in MODELS],
               loc='lower center',bbox_to_anchor=(.5,-.08),ncol=2,frameon=False)
    save(fig,'07_costs_and_placement')


def image_line(name,alt):
    return f'![{alt}]({(OUT/(name+".png")).resolve()})'


def result_table(rows,group_fields):
    grouped=defaultdict(list)
    for row in rows:grouped[tuple(row[k] for k in group_fields)].append(row)
    summary=[]
    for keys,a in grouped.items():
        valid=[r for r in a if r['best_feasible_cost'] is not None]
        summary.append(dict(**dict(zip(group_fields,keys)),batches=len(a),
                            optimal_batches=sum(r['optimum_found'] for r in a),
                            optimal_percent=100*np.mean([r['optimum_found'] for r in a]),
                            feasible_batches=len(valid),no_valid_batches=len(a)-len(valid),
                            median_best_gap_when_feasible=float(np.median([r['best_gap_percent'] for r in valid])) if valid else None,
                            timing_mode=', '.join(sorted({r['timing_mode'] for r in a})),
                            median_serial_batch_seconds=float(np.median([r['batch_seconds'] for r in a]))
                            if all(r['timing_mode']=='serial' for r in a) else None))
    return summary


def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none','axes.spines.top':False,
                         'axes.spines.right':False,'figure.facecolor':'white'})
    main_rows=read_rows('main');size=read_rows('size');timed=read_rows('time');runtime=read_rows('runtime')
    variants=read_rows('variants');controls=read_rows('controls');stein=read_rows('steinlib');neal=read_rows('neal')
    if main_rows:
        optimum_plot(main_rows);quality_plot(main_rows)
    feasibility=feasibility_summary(main_rows)
    if feasibility:
        feasibility_plots(feasibility)
        side_by_side_plots(main_rows,feasibility)
        csv_file('feasibility_summary.csv',feasibility)
    if runtime:runtime_plot(runtime)
    if size:size_plots(size)
    if timed:time_plot(timed)
    if variants:variation_plot(variants)
    summaries=result_table(main_rows,['family','requested_n','model'])
    csv_file('main_summary.csv',summaries)
    for stage,rows in [('variants',variants),('controls',controls),('time',timed),('runtime',runtime),('steinlib',stein),('neal',neal)]:
        groups=['family','requested_n','terminal_mode','model'] if stage=='controls' else ['family','requested_n','model']
        csv_file(stage+'_summary.csv',result_table(rows,groups))
    flat=[]
    for stage in ('main','variants','controls','time','runtime','steinlib','neal'):
        for row in read_rows(stage):
            result={k:v for k,v in row.items() if not isinstance(v,(dict,list))}
            result.update(stage=stage)
            eligible=[r for r in row['reads'] if r['within_budget']]
            result['optimum_read_rate']=row['optimal_reads']/len(eligible) if eligible else None
            result['late_reads_excluded']=sum(not r['within_budget'] for r in row['reads'])
            result['build_prepare_batch_seconds']=row['build_seconds']+row['prepare_seconds']+row['batch_seconds']
            flat.append(result)
    csv_file('all_batches.csv',flat)
    csv_file('model_sizes.csv',size)
    # A separate table retains every variation, rather than collapsing all
    # terminal configurations into a single apparently representative average.
    csv_file('variant_detail.csv',result_table(variants,['family','terminal_fraction_requested','placement','costs','model']))
    csv_file('control_detail.csv',result_table(controls,['family','requested_n','terminal_mode','model']))
    csv_file('steinlib_detail.csv',[{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in stein])
    paired=defaultdict(dict)
    for row in main_rows:paired[row['id'],row['repeat']][row['model']]=row
    paired_gaps=[]
    for (case_id,repeat),pair in paired.items():
        if len(pair)!=2:continue
        f,c=pair['fowler'],pair['chordal']
        paired_gaps.append(dict(id=case_id,repeat=repeat,family=f['family'],requested_n=f['requested_n'],
                                fowler_optimum=f['optimum_found'],chordal_optimum=c['optimum_found'],
                                fowler_gap=f['best_gap_percent'],chordal_gap=c['best_gap_percent'],
                                gap_difference=(c['best_gap_percent']-f['best_gap_percent'])
                                if f['best_gap_percent'] is not None and c['best_gap_percent'] is not None else None))
    csv_file('paired_batches.csv',paired_gaps)

    speed_ratios=[]
    for family in FAMILIES:
        medians={m:np.median([r['batch_seconds'] for r in runtime if r['family']==family and r['model']==m])
                 for m in MODELS}
        if all(np.isfinite(v) and v>0 for v in medians.values()):
            speed_ratios.append(medians['fowler']/medians['chordal'])
    speed_text=(f'At approximately 32 vertices, chordal’s median 100-read batch was '
                f'{min(speed_ratios):.1f}–{max(speed_ratios):.1f} times faster across the nine families on this machine.'
                if speed_ratios else '')
    time_counts={m:(sum(r['optimum_found'] for r in timed if r['model']==m),
                    sum(r['model']==m for r in timed)) for m in MODELS}
    time_text=(f"Across the nine families, Fowler found an optimum within two seconds on {time_counts['fowler'][0]}/{time_counts['fowler'][1]} instances; "
               f"chordal did so on {time_counts['chordal'][0]}/{time_counts['chordal'][1]}. These are observed outcomes from one timed batch per instance.")

    report=['# Fowler vs chordal: a comparison in 100 attempts','',
            'Both formulations solve the same undirected, edge-weighted Steiner Tree Problem: find a minimum-cost tree connecting every terminal, using optional nonterminal vertices when useful.','',
            '**One batch means 100 independent SA attempts, each with 5,000 sweeps.** Success means at least one attempt returns a valid Steiner tree with the independently known minimum cost.','',
            'The main experiment uses OpenJij SA. Each cell below contains five graph instances, with three independent batches per instance: **15 batches per model and graph-size setting**. A result such as 12/15 describes observed batch successes on this test set, not a guarantee for every graph of that type.','',
            '## 1. How often do we find the optimum?','',image_line('01_optimum_found','Batches finding the optimum'),'',
            f"Side-by-side bar chart: [PNG]({(OUT/'01b_optimum_found_bars.png').resolve()}) · [editable SVG]({(OUT/'01b_optimum_found_bars.svg').resolve()}).",'']
    report+=['| Graph family | ≈12 vertices, Fowler / chordal | ≈20 vertices, Fowler / chordal | ≈32 vertices, Fowler / chordal |',
             '|---|---:|---:|---:|']
    for family in FAMILIES:
        cells=[]
        for n in (12,20,32):
            a=[r for r in main_rows if r['family']==family and r['requested_n']==n]
            counts=[(sum(r['optimum_found'] for r in a if r['model']==m),sum(r['model']==m for r in a)) for m in MODELS]
            cells.append(' vs '.join(f'{win}/{total}' for win,total in counts))
        report.append('| '+LABELS[family]+' | '+' | '.join(cells)+' |')
    report+=['','Each numerator counts whole batches, not individual reads. Results cover 135 graph instances and 810 batches when complete. Grid sizes are rounded; the largest square grids have 30 rather than 32 vertices.','',
             '### How often do we find a feasible tree?','',
             'A feasible result is a rooted tree connecting every terminal. Its cost may exceed the optimum. Feasibility is checked on selected edges; auxiliary ordering bits are not required to have zero penalty. No repair or pruning is applied.','',
             '**Per-read rate:** the fraction of individual SA reads that return a feasible tree. Each cell pools 1,500 reads: five graph instances × three batches × 100 reads. These are observed frequencies on these instances, not universal probabilities.','',
             image_line('08_feasible_reads','Fraction of individual reads returning a feasible tree'),'',
             f"Side-by-side bar chart: [PNG]({(OUT/'08c_feasible_reads_bars.png').resolve()}) · [editable SVG]({(OUT/'08c_feasible_reads_bars.svg').resolve()}).",'',
             '**Per-batch success:** the number of 100-read batches containing at least one feasible read, out of 15. A high batch-success rate can coexist with a low per-read rate. For example, on the largest 4-row grids, Fowler has 33/1,500 feasible reads (2.2%) while chordal has 761/1,500 (50.7%); both find a feasible tree in all 15 batches.','',
             image_line('08b_feasible_batches','Batches finding at least one feasible tree'),'',
             f"Side-by-side bar chart: [PNG]({(OUT/'08d_feasible_batches_bars.png').resolve()}) · [editable SVG]({(OUT/'08d_feasible_batches_bars.svg').resolve()}).",'',
             'Exact numerators and denominators for both metrics are saved in feasibility_summary.csv.','',
             '## 2. If we miss the optimum, how good is the tree?','',
             'For optimum cost C* and best valid cost C, the gap is 100 × (C − C*) / C*. A zero gap is optimal. A 20% gap means the best tree costs 20% more than optimal. If no valid tree is found, the gap is undefined and the batch appears in the gray category.','',
             image_line('02_solution_quality','Quality of the best tree in each batch'),'',
             'Every batch appears in this chart. Failed batches are never assigned an invented numerical gap or silently removed. Exact gaps and missing outcomes are in all_batches.csv.','',
             'Low completion width predicts compact ordering terms; it does not by itself predict SA success. For example, neither model found an optimum on the largest 4-tree instances in these batches, despite their small completion width. The chosen penalty rule guarantees the intended exact optimum, but this experiment does not identify which energy-landscape or temperature-schedule effects cause the heuristic misses.','',
             '## 3. How much smaller is the QUBO?','',
             image_line('03_model_size','Reduction in total model size'),'',
             'Both models retain exactly the same allowed solution edges and Fowler parent penalties. Only the ordering variables and triangle penalties change. Counts include all binary variables and all unique nonzero quadratic couplings after collecting coefficients.','',
             image_line('03b_size_growth','Model reduction across sizes'),'',
             'Bounded-width families and fixed-density random graphs have different scaling. Sparse random and regular graphs can still have widths growing with n; increasing savings over these tested sizes do not prove a reduction approaching 100% asymptotically. The recorded completion edges, triangles, and elimination width are available in model_sizes.csv.','',
             '## 4. How much time do 100 attempts take?','',image_line('04_runtime','Runtime per 100-read batch'),'',
             'These are dedicated serial runs: both models receive 100 attempts at 5,000 sweeps. A sweep visits every variable, so equal reads and sweeps need not require equal computation or time. Bars show the median over three matched graph instances per family at the largest synthetic size. Model construction and one-time sampler preparation are logged separately. Energy checking and tree decoding follow outside the sampling timer. Concurrent quality-run timings are excluded.','',
             speed_text,'',
             '## 5. What if we give both models the same time?','',image_line('05_equal_time','Optimum finding under a 2-second deadline'),'',
             'This is a separate experiment on the 45 instances with approximately 20 vertices. Each model gets a 2-second sampling deadline, without a read-count target. A read that finishes after the deadline is excluded from success and quality metrics. The underlying call can return slightly later; the overrun gives no extra eligible solution. Preparation and model construction are outside the sampling deadline. There is one timed batch per instance (five per family), so these results are exploratory.','',
             time_text,'',
             '## 6. What changes when we change the STP instance?','',
             'The secondary study holds the topology, edge weights, and root fixed while changing terminals. Cost comparisons hold topology and terminals fixed. It covers square grids, 4-regular graphs, and dense random graphs, with 20 vertices and three graph instances per setting.','',
             '| Factor | Settings | Why it is useful |','|---|---|---|',
             '| Terminal count | 3, 6, 12 of 20 vertices | Compare few and many required vertices |',
             '| Placement | Uniform random; clustered around the fixed root | Compare dispersed and local connection tasks |',
             '| Edge costs | Random integers 1–10; all costs equal to 1 | Compare weighted cost with minimum edge count |','',
             image_line('06_terminal_counts','Terminal-count comparison'),'',
             image_line('07_costs_and_placement','Cost and placement comparison'),'',
             'Each secondary instance receives one 100-read batch per model. The small counts should be read as a sensitivity check. Every terminal-count, placement, and cost combination is retained in variant_detail.csv.','',
             'The uniform, random-cost, 6-terminal baseline uses the same instances and deterministic read seeds as repeat 0 in the main study. The secondary sections are matched comparisons, and are not pooled as additional independent main-test evidence.','',
             '## 7. Controls and established benchmarks','',
             'Tree and complete-graph controls are included, along with two-terminal cases (shortest path) and all-terminal cases (minimum spanning tree). Their exact costs are independently computable. See control_detail.csv.','',
             '| Control | Vertices | Fowler optimal batches | Chordal optimal batches |','|---|---:|---:|---:|']
    for family in ('tree','complete','grid_square','regular4'):
        modes=('fraction',) if family in ('tree','complete') else ('two','all')
        for n in (12,20):
            for mode in modes:
                a=[r for r in controls if r['family']==family and r['requested_n']==n and r['terminal_mode']==mode]
                if not a:continue
                cells=[]
                for model in MODELS:
                    selected=[r for r in a if r['model']==model]
                    cells.append(f"{sum(r['optimum_found'] for r in selected)}/{len(selected)}")
                label=LABELS[family]+('' if mode=='fraction' else ' — '+('2 terminals' if mode=='two' else 'all terminals'))
                report.append(f'| {label} | {n} | {cells[0]} | {cells[1]} |')
    report+=['',
             'Six SteinLib B instances, b01–b06, provide standard weighted graphs with 50 vertices, two edge densities, and three terminal counts. Each gets one 100-read batch per model, using the published optimal cost. The original study retained all 18 B instances at its earlier, smaller read/sweep budget; those results are not mixed into this study.','',
             '| Instance | Optimum cost | Fowler best cost / gap | Chordal best cost / gap |','|---|---:|---:|---:|']
    for name in [f'b{i:02}' for i in range(1,7)]:
        a={r['model']:r for r in stein if r['id']==name}
        if len(a)!=2:continue
        def desc(r):
            return 'No valid tree' if r['best_feasible_cost'] is None else f"{r['best_feasible_cost']} / {r['best_gap_percent']:.1f}%"
        report.append(f"| {name} | {a['fowler']['optimum']} | {desc(a['fowler'])} | {desc(a['chordal'])} |")
    report+=['','## Why these graph families?','',
             '| Family | Structural question |','|---|---|',
             '| 2-trees and 4-trees | What happens when a bounded-width graph is already chordal? |',
             '| 2-row and 4-row grids | What happens when fill edges are needed but a small-width completion exists? |',
             '| Square grids | How does a growing grid boundary affect completion size? |',
             '| 3-regular and 4-regular | Is low original degree enough to obtain a small completion? |',
             '| Sparse random, m = 2n | What changes when degrees vary while average degree stays fixed? |',
             '| Random, density 0.3 | What happens when the edge count grows quadratically with vertices? |','',
             'The random-graph labels describe generation rules. At 12 vertices, m = 2n gives 24 edges, while density 0.3 gives 20 edges; the former can be denser at small sizes. The fixed-density family becomes progressively denser as n grows.','',
             '### What completion widths did we actually obtain?','',
             'Here w is the maximum number of remaining neighbors when eliminating a vertex, after adding fill edges, on the graph with the root removed. It is the width of our deterministic min-fill order, not the minimum over every possible order (treewidth). Values below are means over the size-study instances.','',
             '| Family | Mean w at ≈20 vertices | Mean w at ≈160 vertices |','|---|---:|---:|']
    for family in FAMILIES+('tree','complete'):
        widths=[]
        for n in (20,160):
            a=[r['elimination_width'] for r in size if r['family']==family and r['requested_n']==n]
            widths.append(f'{np.mean(a):.1f}' if a else '—')
        report.append('| '+LABELS[family]+' | '+' | '.join(widths)+' |')
    report+=['',
             'This explains the different size trends: the two strip widths remain small, while the fixed-density completion occupies a large fraction of all possible ordering pairs. Low original degree alone does not guarantee small completion width, as the regular-graph rows illustrate. Width bounds the ordering variables and triangle terms; total QUBO size also includes edge variables and parent penalties.','',
             '## What was held fixed?','',
             '- OpenJij SA, 100 reads × 5,000 sweeps, with a distinct deterministic seed for each read. No parameter calibration was performed.',
             '- Same input graph, terminals, root, costs, and safe penalty weight for the two models. Penalty weight is one plus a feasible pruned-MST cost; the known optimum is not used to set it.',
             '- The main graphs use about 30% terminals (at least three), uniformly selected, with integer edge costs from 1 to 10. The root is vertex 0 and remains fixed across terminal variations.',
             '- OpenJij models are prepared once per formulation and reused through the public sampler API. Quality-only runs use three worker processes with one OpenMP thread each. Runtime and equal-time experiments run separately and serially. Graph-to-QUBO and sampler preparation time are stored separately.',
             '- Both builders are serialized into a common canonical semantic variable order, with edge variables before ordering variables. This matters because the [OpenJij updater scans indices sequentially](https://raw.githubusercontent.com/OpenJij/OpenJij/v0.10.17/include/openjij/updater/single_spin_flip.hpp). Six complete-graph controls have identical serialized QUBOs and temperature ranges in both formulations; a seeded sampling check also matches exactly. See canonical_order_validation.json.',
             '- Min-fill completion is deterministic. Reported w is the selected order’s width, not an exact treewidth claim.',
             '- All sampled energies are independently recomputed with dimod; direct polynomial and OpenJij energy checks are also performed. A small matched Neal SA comparison is stored in neal.jsonl.',
             '- Each read is decoded independently: selected arcs must form a rooted tree spanning all terminals. Optimality is assessed by its actual edge cost, regardless of whether auxiliary ordering bits have zero penalty. No repair or pruning is applied to sampled solutions.',
             '- Exact synthetic reference costs come from terminal-subset dynamic programming, independently validated against all 120 previous Gurobi-certified references and nine exhaustive small cases. Reference validation is saved in reference_validation.json.',
             '- The previous correctness audit remains 48/48 certified for both formulations, with all seven former timeouts resolved without a time limit. No old results have been overwritten.',
             '- Explicit feasible, zero-penalty tree assignments were also checked on all five largest narrow-grid instances in both models. These witnesses were used only for validation, not to initialize SA. See feasibility_witness_checks.json.',
             '- A preliminary sampling run used builder insertion order. It is archived separately in chordal_fixed_sa_2026-10-17/ and is superseded by this canonical-order study. Its invariant input instances, exact reference costs, and model-size counts are reused; its sampling outcomes are not mixed into these results.',
             '- SQA remains the previous eight-run, short pilot. This report’s performance comparisons concern SA; no large SQA batch was launched.','',
             '## Files and reproduction','',
             '- all_batches.csv: one row per batch; optimum found, best cost, gap, validity, runtime, seeds, and parameters.',
             '- main_summary.csv: the counts shown in the main optimum plot.',
             '- feasibility_summary.csv: feasible-read counts and rates, plus batches finding at least one feasible tree.',
             '- paired_batches.csv: comparisons on identical graph instances and repeat indices.',
             '- model_sizes.csv: exact structural counts, widths, fill edges, and triangle counts.',
             '- instances/: complete input instances. Raw JSONL files retain every read’s seed, energy, cost, and completion time.',
             '- protocol.json: fixed settings, package versions, and source hashes. All figures are available as PNG and editable SVG.',
             '- audit.json: completeness, metric checks, serial seed reproduction, identical complete-graph controls, and unchanged core models.','',
             '```sh',
             'for stage in environment validate main variants controls neal size steinlib runtime time; do',
             '  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 venv/bin/python -m SteinerTreeProblemQUBO.research.run_clear_comparison --stage "$stage"',
             'done',
             'PYTHONDONTWRITEBYTECODE=1 venv/bin/python -m SteinerTreeProblemQUBO.research.audit_clear_comparison',
             'PYTHONDONTWRITEBYTECODE=1 venv/bin/python -m SteinerTreeProblemQUBO.research.plot_clear_comparison','```','']
    (OUT/'REPORT.md').write_text('\n'.join(report))
    largest=[r for r in main_rows if r['requested_n']==32]
    quick=['# Results: Fowler vs chordal','',
           '**Setting:** OpenJij simulated annealing; 100 independent reads per batch; 5,000 sweeps per read. Both models receive the same graph, terminals, weights, root, penalty rule, and canonical variable-ordering convention.','',
           '**Main test set:** nine graph configurations × three sizes × five instances. Each instance gets three independent batches per model.','',
           '## Optimum-finding across graph sizes','',
           '| Vertices, approximately | Fowler: optimal batches | Chordal: optimal batches |','|---|---:|---:|']
    for n in (12,20,32):
        cells=[]
        for model in MODELS:
            a=[r for r in main_rows if r['requested_n']==n and r['model']==model]
            cells.append(f"{sum(r['optimum_found'] for r in a)} / {len(a)}")
        quick.append(f'| {n} | {cells[0]} | {cells[1]} |')
    quick+=['','Each size includes nine graph configurations, five instances per configuration, and three independent batches per instance: 135 batches per model. Exact optimum-finding is difficult at the largest size under this fixed setting. The graph-by-graph chart below also shows cases where Fowler has the higher observed count.','',
           '## The largest synthetic instances, at a glance','',
           '| Outcome after 100 reads | Fowler | Chordal |','|---|---:|---:|']
    for text,predicate in [('Found an optimal tree',lambda r:r['optimum_found']),
                           ('Found a tree within 20% of optimal, including optima',lambda r:r['best_gap_percent'] is not None and r['best_gap_percent']<=20+1e-7),
                           ('Found no valid tree',lambda r:r['best_feasible_cost'] is None)]:
        entries=[]
        for model in MODELS:
            a=[r for r in largest if r['model']==model]
            entries.append(f'{sum(predicate(r) for r in a)} / {len(a)} batches')
        quick.append('| '+text+' | '+' | '.join(entries)+' |')
    quick+=['','This table aggregates approximately 32-vertex instances. The graph-by-graph plots below show where the differences come from. Small differences in counts are preliminary evidence on this finite test set.','',
            '**How to interpret this:** chordal compression is substantial on many graph families, and the observed optimum-finding counts improve overall. Exact optima remain rare at the largest tested size under this setting. A smaller model alone does not guarantee that SA finds the best tree.','',
            '## 1. Did we find the optimum?','',
            'A cell marked **12/15** means 12 of the 15 independent batches found at least one optimal tree. It does not mean 12 individual reads succeeded. Each cell uses five instances, with three batches on each.','',
            image_line('01_optimum_found','Optimum found in a batch of 100 reads'),'',
            f"Side-by-side bar chart: [PNG]({(OUT/'01b_optimum_found_bars.png').resolve()}) · [editable SVG]({(OUT/'01b_optimum_found_bars.svg').resolve()}).",'',
            '### How often do we find any feasible tree?','',
            'Here each percentage counts individual reads returning a valid tree connecting every terminal; the tree need not be optimal. Each cell contains 1,500 reads. Feasibility is assessed on the selected edges, without repair or pruning.','',
            image_line('08_feasible_reads','Fraction of individual reads returning a feasible tree'),'',
            f"Side-by-side bar chart: [PNG]({(OUT/'08c_feasible_reads_bars.png').resolve()}) · [editable SVG]({(OUT/'08c_feasible_reads_bars.svg').resolve()}).",'',
            f"The [batch feasibility plot]({(OUT/'08b_feasible_batches.png').resolve()}) instead counts batches containing at least one valid tree, out of 15. Exact counts for both views are in [feasibility_summary.csv]({(OUT/'feasibility_summary.csv').resolve()}).",'',
            f"Side-by-side batch feasibility bars: [PNG]({(OUT/'08d_feasible_batches_bars.png').resolve()}) · [editable SVG]({(OUT/'08d_feasible_batches_bars.svg').resolve()}).",'',
            '## 2. How good were the trees when we missed?','',
            '“Within 5%” means the best tree cost at most 5% more than the known optimum. Gray means no valid tree was found. Every batch is included.','',
            image_line('02_solution_quality','Best tree quality with failures shown'),'',
            '## 3. How much smaller is the model?','',
            'A 90% reduction means the chordal model uses one tenth as many variables or couplings as Fowler. These counts include the whole QUBO.','',
            image_line('03_model_size','Whole-QUBO size reduction'),'',
            '## 4. How long do the same 100 attempts take?','',
            'Both models receive 100 reads with 5,000 sweeps each. A sweep visits every variable, so a smaller model can finish its 100 attempts sooner.','',
            speed_text,'',
            image_line('04_runtime','Time for 100 attempts'),'',
            '## 5. What happens with the same sampling time?','',
            'A separate run gives each model a 2-second deadline. Any result arriving after the deadline is excluded. Labels show how many of five instances were solved optimally.','',
            time_text,'',
            image_line('05_equal_time','Optimum found within two seconds'),'',
            f"The [full report]({(OUT/'REPORT.md').resolve()}) includes terminal and cost variations, shortest-path/MST controls, SteinLib benchmarks, the exact-reference checks, and all methodological details. PNG and SVG copies of every figure are in this folder.",'']
    (OUT/'RESULTS.md').write_text('\n'.join(quick))
    summary=dict(main_instances=len({r['id'] for r in main_rows}),main_batches=len(main_rows),
                 main_reads=sum(len(r['reads']) for r in main_rows),
                 stages={s:len(read_rows(s)) for s in ('main','variants','controls','time','runtime','neal','size','steinlib')})
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
