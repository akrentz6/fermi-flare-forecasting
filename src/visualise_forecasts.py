#!/usr/bin/env python3
from __future__ import annotations

import argparse
import html
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             precision_recall_curve, roc_curve)

if __package__:
    from .build_forecast_dataset import flare_outcomes, onset_in_window
    from .models.forecast_targets import (
        MIN_FLARE_OBSERVATIONS, ONSET_TARGET, TRIGGER_DAYS, TRIGGER_TARGET, WATCH_DAYS, WATCH_TARGET,
    )
else:
    from build_forecast_dataset import flare_outcomes, onset_in_window
    from models.forecast_targets import (
        MIN_FLARE_OBSERVATIONS, ONSET_TARGET, TRIGGER_DAYS, TRIGGER_TARGET, WATCH_DAYS, WATCH_TARGET,
    )

KEY = ['source', 'time_MJD']
TARGETS = {ONSET_TARGET: ('onset', WATCH_DAYS), 'target_flare_90d': ('onset', WATCH_DAYS),
           WATCH_TARGET: ('watch', WATCH_DAYS), TRIGGER_TARGET: ('trigger', TRIGGER_DAYS)}
TASK_NAMES = {'onset': 'Flare onset', 'watch': 'WATCH', 'trigger': 'TRIGGER'}
TASK_OUTCOMES = {
    'onset': 'a flare onset',
    'watch': f'at least {MIN_FLARE_OBSERVATIONS} observations during catalogue flares',
    'trigger': f'the onset of a flare with at least {MIN_FLARE_OBSERVATIONS} observations',
}
BASELINES = ('climatology', 'pooled')
COLORS = {'tcn': '#0072B2', 'lightgbm': '#009E73', 'discrete_hazard': '#CC79A7',
          'climatology': '#666666', 'pooled': '#B49A74'}
EXTRA = ['#E69F00', '#56B4E9', '#332288', '#882255', '#44AA99']
RED = '#D55E00'
LABELS = {'tcn': 'TCN', 'lightgbm': 'LightGBM', 'discrete_hazard': 'Discrete hazard',
          'climatology': 'Source climatology', 'pooled': 'Pooled climatology'}


def label(m):
    return LABELS.get(m, m.replace('_', ' '))


def load_runs(path):
    """Read archive directly (no extraction) or recurse through a directory."""
    archive = zipfile.ZipFile(path) if path.is_file() and zipfile.is_zipfile(path) else None
    if archive:
        names = [n for n in archive.namelist() if '__MACOSX' not in PurePosixPath(n).parts
                 and PurePosixPath(n).name == 'predictions.csv']
        def read(n):
            return pd.read_csv(archive.open(n))
        def meta(n):
            return json.loads(archive.read(n)) if n in archive.namelist() else {}
    else:
        if not path.is_dir():
            raise ValueError(f'Not a forecast directory or ZIP: {path}')
        names = [str(p.relative_to(path)) for p in path.rglob('predictions.csv')]
        def read(n):
            return pd.read_csv(path / n)
        def meta(n):
            p = path / n
            return json.loads(p.read_text()) if p.exists() else {}
    runs = defaultdict(list)
    try:
        for name in sorted(names):
            parts = PurePosixPath(name).parts
            if len(parts) < 3:
                raise ValueError(f'Expected MODEL/SPLIT/predictions.csv: {name}')
            model_dir, split = parts[-3:-1]
            df = read(name)
            targets = [c for c in df if c in TARGETS]
            if len(targets) != 1:
                raise ValueError(f'{name}: expected exactly one forecast target from {", ".join(TARGETS)}')
            target = targets[0]
            task, horizon = TARGETS[target]
            model = model_dir if model_dir in df else model_dir.removesuffix(f'_{task}')
            cols = [m for m in (*BASELINES, model) if m in df]
            cols = list(dict.fromkeys(cols))
            if model not in cols or not set(KEY).issubset(df):
                raise ValueError(f'{name}: missing model probability or source/time columns')
            df = df[KEY + [target] + cols].rename(columns={target: 'target'})
            if df[KEY].isna().any().any() or df.duplicated(KEY).any():
                raise ValueError(f'{name}: missing or duplicate forecast keys')
            df['source'] = df.source.astype(str)
            if not np.isfinite(df.time_MJD).all() or not df.target.isin([0, 1]).all():
                raise ValueError(f'{name}: invalid time or binary target')
            for m in cols:
                if not np.isfinite(df[m]).all() or not df[m].between(0, 1).all():
                    raise ValueError(f'{name}: invalid probability in {m}')
            metrics = meta(str(PurePosixPath(name).with_name('metrics.json')))
            runs[task, horizon, split].append((name, model, df.set_index(KEY).sort_index(), cols, metrics))
    finally:
        if archive:
            archive.close()
    if not runs:
        raise ValueError('No prediction CSVs found')
    return runs


def combine(entries):
    """Use an identical forecast cohort; never silently inner-join or average runs."""
    first = entries[0][2]
    df = first[['target']].copy()
    metadata = {}
    primary = set()
    for name, model, data, cols, metrics in entries:
        if model in primary:
            raise ValueError(f'Duplicate run for {model}; select one experiment directory')
        primary.add(model)
        if not first.index.equals(data.index) or not first.target.equals(data.target):
            raise ValueError(f'Forecast keys or targets differ in {name}; compare matching runs')
        for m in cols:
            if m in df and not np.allclose(df[m], data[m], rtol=1e-7, atol=1e-10):
                raise ValueError(f'Inconsistent shared predictions for {m} in {name}')
            df[m] = data[m]
            if m in metrics and (m == model or m not in metadata):
                metadata[m] = metrics[m]
    models = sorted([c for c in df if c != 'target'], key=lambda m: (m in BASELINES, m))
    palette = {m: COLORS.get(m, EXTRA[i % len(EXTRA)]) for i, m in enumerate(models)}
    thresholds = {}
    for m in models:
        t = metadata.get(m, {}).get('alerts', {}).get('threshold')
        if isinstance(t, (int, float)) and np.isfinite(t) and 0 <= t <= 1:
            thresholds[m] = float(t)
    return df.reset_index(), models, palette, thresholds, metadata


def read_optional(path, required):
    if path is None or not path.is_file():
        print(f'Optional data not found: {path}; related panels omitted.')
        return None
    df = pd.read_csv(path, usecols=lambda c: c in required or c in ('flux_error', 'threshold'))
    if not set(required).issubset(df):
        raise ValueError(f'{path}: expected columns {required}')
    df['source'] = df.source.astype(str)
    return df


def verify_targets(source, task, horizon, origins, saved, observations, event_times):
    if task == 'onset':
        expected = onset_in_window(np.sort(event_times[:, 0]), origins, horizon)
    else:
        times = np.sort(observations.time_MJD.to_numpy(float)) if observations is not None else np.array([])
        positions = np.searchsorted(times, origins)
        if (positions == len(times)).any() or not np.array_equal(times[positions], origins):
            raise ValueError(f'{source}: forecast origins do not match the supplied light curve; '
                             'provide the observations used to train these models, or --no-events')
        target = WATCH_TARGET if task == 'watch' else TRIGGER_TARGET
        expected = flare_outcomes(times, *event_times.T)[target][positions]
    if not np.array_equal(expected, saved):
        raise ValueError(f'{source}: supplied catalogue does not reproduce the saved {task} targets; '
                         'provide the matching catalogue or use --no-events')


def prepare_sources(df, models, thresholds, obs, events, task, horizon, show_flux):
    out, rows, examples = {}, [], []
    obs_groups = {} if obs is None else dict(tuple(obs.groupby('source')))
    event_groups = {} if events is None else dict(tuple(events.groupby('source')))
    for source, g in df.groupby('source', sort=True):
        g = g.sort_values('time_MJD')
        t = g.time_MJD.to_numpy(float)
        y = g.target.to_numpy(int)
        payload = {'t': t.tolist(), 'y': y.tolist(),
                   'p': {m: g[m].tolist() for m in models}, 'events': [], 'flux': None}
        # Show outcomes after the last eligible forecast, including the full horizon.
        lo, hi = t[0], t[-1] + horizon
        if show_flux and source in obs_groups:
            a = obs_groups[source]
            a = a[a.time_MJD.between(lo, hi)].sort_values('time_MJD')
            a = a[np.isfinite(a.time_MJD) & np.isfinite(a.flux)]
            if not a.empty:
                payload['flux'] = {'t': a.time_MJD.tolist(), 'v': a.flux.tolist()}
                if 'flux_error' in a:
                    payload['flux']['err'] = [float(x) if np.isfinite(x) and x > 0 else None
                                              for x in a.flux_error]
        if source in event_groups:
            a = event_groups[source]
            a = a[(a.end_MJD >= lo) & (a.start_MJD <= hi)].sort_values('start_MJD')
            payload['events'] = a[['start_MJD', 'end_MJD']].to_numpy(float).tolist()
        if events is not None and (task == 'onset' or obs is not None):
            event_times = (event_groups[source][['start_MJD', 'end_MJD']].to_numpy(float)
                           if source in event_groups else np.empty((0, 2)))
            verify_targets(source, task, horizon, t, y, obs_groups.get(source), event_times)
        for m in models:
            p = g[m].to_numpy()
            brier = float(np.mean((p - y)**2))
            auc = float(roc_auc_score(y, p)) if np.unique(y).size == 2 else np.nan
            rows.append({'source': source, 'model': m, 'forecasts': len(y), 'positive_rate': y.mean(),
                         'brier': brier, 'within_source_auc': auc})
            if m not in thresholds or m in BASELINES:
                continue
            warn = p >= thresholds[m]
            # These are forecast-origin classifications, NOT deduplicated alert episodes.
            for category, mask in [('Successful warning window', warn & (y == 1)),
                                   ('Missed positive window', ~warn & (y == 1)),
                                   ('False warning window', warn & (y == 0))]:
                idx = np.flatnonzero(mask)
                if len(idx):
                    # Median probability among examples, rather than most extreme point.
                    j = idx[np.argsort(p[idx], kind='stable')[len(idx)//2]]
                    examples.append({'source': source, 'model': m, 'category': category,
                                     'time_MJD': float(t[j]), 'probability': float(p[j]),
                                     'target': int(y[j])})
        out[source] = payload
    scores = pd.DataFrame(rows)
    ex = pd.DataFrame(examples, columns=['source','model','category','time_MJD','probability','target'])
    selected = []
    for _, g in ex.groupby(['model','category'], sort=True):
        g = g.sort_values(['probability','source'])
        selected.append(g.iloc[len(g)//2].to_dict())
    # Representative source by median within-source AUC, for each trained model.
    for m in models:
        if m in BASELINES:
            continue
        g = scores[(scores.model == m) & scores.within_source_auc.notna()].sort_values(['within_source_auc','source'])
        if len(g):
            s = g.iloc[len(g)//2].source
            selected.append({'source': s, 'model': m, 'category': 'Median within-source AUC',
                             'time_MJD': None, 'probability': None, 'target': None})
    return out, scores, selected


def style(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(alpha=.18)
    ax.set_axisbelow(True)


def save(fig, path, dpi):
    fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def aggregate(df, models, palette, meta, scores, folder, task, horizon, split, dpi):
    y = df.target.to_numpy(int)
    bins = np.linspace(0, 1, 11)
    fig, ax = plt.subplots(figsize=(7.5, 6), layout='constrained')
    ax.plot([0,1],[0,1], '--', color='0.55', label='Perfect calibration')
    stats = []
    for m in models:
        p = df[m].to_numpy()
        b = np.minimum(np.searchsorted(bins, p, side='right')-1, len(bins)-2)
        table = pd.DataFrame({'bin': b, 'p': p, 'y': y}).groupby('bin').agg(
            mean_prediction=('p','mean'), observed_frequency=('y','mean'), n=('y','size')).reset_index()
        ax.plot(table.mean_prediction, table.observed_frequency, color=palette[m], alpha=.7, lw=1.3)
        ax.scatter(table.mean_prediction, table.observed_frequency, s=15+100*table.n/len(y),
                   color=palette[m], label=label(m))
        table['model'] = m
        stats.append(table)
    ax.set(xlim=(0,1), ylim=(0,1), xlabel='Predicted probability', ylabel='Observed frequency',
           title=f'{horizon}-day {TASK_NAMES[task]} calibration | {split}')
    ax.xaxis.set_major_formatter(PercentFormatter(1)); ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(fontsize=9); style(ax)
    save(fig, folder/'calibration.png', dpi)
    pd.concat(stats).to_csv(folder/'calibration_bins.csv', index=False)

    ncols = min(3,len(models)); nrows = (len(models)+ncols-1)//ncols
    fig, axs = plt.subplots(nrows,ncols, figsize=(4.6*ncols,3.5*nrows), squeeze=False,
                            sharex=True, sharey=True, layout='constrained')
    for ax,m in zip(axs.flat,models):
        for v,c,l in [(0,'#0072B2','Negative target'),(1,RED,'Positive target')]:
            x = df.loc[df.target == v,m].to_numpy()
            if len(x):
                ax.hist(x, bins=bins, weights=np.ones(len(x))/len(x), histtype='stepfilled',
                        alpha=.32, color=c, label=l)
                ax.hist(x, bins=bins, weights=np.ones(len(x))/len(x), histtype='step', color=c)
        ax.set_title(label(m)); ax.set_xlim(0,1); ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1)); style(ax)
    for ax in list(axs.flat)[len(models):]: ax.set_visible(False)
    axs.flat[0].legend(fontsize=8)
    fig.supxlabel('Predicted probability'); fig.supylabel('Fraction within each actual-outcome class')
    fig.suptitle(f'Predictions grouped by actual outcome | {horizon} days, {split}')
    save(fig, folder/'prediction_distributions.png', dpi)

    fig, (a,b) = plt.subplots(1,2,figsize=(12,5),layout='constrained')
    a.plot([0,1],[0,1],'--',color='0.6'); b.axhline(y.mean(),ls='--',color='0.6',label='Prevalence')
    summary=[]
    baseline_brier = np.mean((df.climatology-y)**2) if 'climatology' in df else np.nan
    for m in models:
        p=df[m].to_numpy(); br=float(np.mean((p-y)**2)); q=np.clip(p,1e-15,1-1e-15)
        row={'model':m,'brier':br,'brier_skill':1-br/baseline_brier if baseline_brier>0 else np.nan,
             'log_loss':float(-np.mean(y*np.log(q)+(1-y)*np.log1p(-q))),
             'within_source_auc':scores.loc[scores.model==m,'within_source_auc'].mean(),
             'sources_with_both_classes':int(scores.loc[scores.model==m,'within_source_auc'].notna().sum())}
        if np.unique(y).size==2:
            fpr,tpr,_=roc_curve(y,p); prec,rec,_=precision_recall_curve(y,p)
            row['roc_auc']=roc_auc_score(y,p); row['average_precision']=average_precision_score(y,p)
            a.plot(fpr,tpr,color=palette[m],label=f'{label(m)} ({row["roc_auc"]:.3f})')
            b.plot(rec,prec,color=palette[m],label=f'{label(m)} ({row["average_precision"]:.3f})')
        alert=meta.get(m,{}).get('alerts',{}).get('test',{})
        if alert:
            n=alert.get('eligible_onsets',0)
            row['event_recall']=alert.get('distinct_onsets_warned',0)/n if n else np.nan
            row['false_alerts_per_source_year']=alert.get('false_alerts_per_source_year',np.nan)
            row['median_lead_days']=np.median(alert['lead_days']) if alert.get('lead_days') else np.nan
        summary.append(row)
    for ax,xlab,ylab,title in [(a,'False-positive rate','True-positive rate','ROC curve'),
                               (b,'Recall','Precision','Precision–recall curve')]:
        ax.set(xlim=(0,1),ylim=(0,1),xlabel=xlab,ylabel=ylab,title=title); style(ax)
        if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=8)
    fig.suptitle(f'Discrimination | {horizon} days, {split}')
    save(fig,folder/'discrimination.png',dpi)
    result=pd.DataFrame(summary); result.to_csv(folder/'model_summary.csv',index=False)

    fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained')
    samples=[scores.loc[scores.model==m,'within_source_auc'].dropna().to_numpy() for m in models]
    valid=[(m,x) for m,x in zip(models,samples) if len(x)]
    if valid:
        ax.boxplot([x for m,x in valid],showfliers=False)
        ax.set_xticks(range(1,len(valid)+1),[label(m) for m,x in valid],rotation=15)
        ax.scatter(range(1,len(valid)+1),[x.mean() for m,x in valid],marker='D',color=RED,label='Mean')
        ax.axhline(.5,ls='--',color='0.5',label='Random ranking'); ax.legend()
    else: ax.text(.5,.5,'No sources have both target classes',ha='center',transform=ax.transAxes)
    ax.set(ylim=(0,1),ylabel='ROC-AUC within a source',title='Can models rank times within individual sources?')
    style(ax); save(fig,folder/'within_source_auc.png',dpi)
    return result


def static_source(source, d, models, palette, task, horizon, split, path, dpi, gap):
    has_flux=d['flux'] is not None
    fig, axes=plt.subplots(3 if has_flux else 2,1,sharex=True,figsize=(12,7 if has_flux else 5.4),
                           gridspec_kw={'height_ratios':[2,2.5,0.8] if has_flux else [2.5,.8]},layout='constrained')
    ax, target=axes[-2:]; t=np.asarray(d['t']); y=np.asarray(d['y'])
    if has_flux:
        f=d['flux']; axes[0].errorbar(f['t'],f['v'],yerr=[np.nan if x is None else x for x in f['err']] if 'err' in f else None,
                                     fmt='.',ms=3,lw=.5,color='0.3'); axes[0].set_ylabel('Photon flux\n(ph/cm²/s)')
        for a,b in d['events']: axes[0].axvspan(a,b,color=RED,alpha=.2)
        axes[0].set_title('Observed light curve (orange = catalogue flare interval)',loc='left',fontsize=10)
    for m in models:
        p=np.asarray(d['p'][m]); cuts=np.flatnonzero(np.diff(t)>gap)+1
        for i,idx in enumerate(np.split(np.arange(len(t)),cuts)):
            ax.plot(t[idx],p[idx],color=palette[m],lw=1.25,marker='.',ms=2,
                    ls='--' if m in BASELINES else '-',label=label(m) if i==0 else None)
    for a,b in d['events']:
        ax.axvline(a,color=RED,alpha=.45,lw=.8,ls=':')
    ax.set(ylim=(0,1),ylabel='Predicted probability'); ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(ncol=3,fontsize=8,loc='upper right')
    target.scatter(t[y==0],y[y==0],s=6,color='#8494A0'); target.scatter(t[y==1],y[y==1],s=12,color=RED)
    target.set(ylim=(-.35,1.35),yticks=[0,1],yticklabels=['No','Yes'],ylabel='Actual\ntarget',xlabel='Time (MJD)')
    for a in axes: style(a)
    axes[-1].set_xlim(t[0]-3,t[-1]+horizon+3 if has_flux or d['events'] else t[-1]+3)
    fig.suptitle(f'{source} | {split} | {horizon}-day {TASK_NAMES[task]} forecast')
    save(fig,path,dpi)


# One offline Plotly explorer per task, horizon and split.
HTML = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Flare forecast explorer</title><style>
body{font:15px system-ui,sans-serif;background:#f5f7fa;color:#172636;margin:0}main{max-width:1320px;margin:auto;padding:24px}h1{margin:4px 0}h2{font-size:19px;margin:0 0 12px}p{line-height:1.5}section{background:white;border:1px solid #dce2e9;border-radius:12px;padding:18px;margin:16px 0}label{font-weight:600}select,input,button{font:inherit;padding:7px;border:1px solid #c0cad6;border-radius:5px;background:white}input[type=checkbox]{margin:0 6px 0 0}button{cursor:pointer} .controls{display:flex;flex-wrap:wrap;gap:14px;align-items:center}.muted{color:#526477;font-size:13px}.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}.charts img{width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px;text-align:right;border-bottom:1px solid #e2e7ed}td:first-child,th:first-child{text-align:left}.scroll{overflow:auto}#models{display:flex;gap:12px;flex-wrap:wrap}#plot{width:100%}a{color:#005e9c}.metric{font-weight:650} @media(max-width:600px){main{padding:10px}section{padding:10px}}
</style><script>__PLOTLY__</script></head><body><main>
<a href="../index.html">All experiments</a><h1>Gamma-ray flare forecasting</h1><p id="subtitle"></p>
<section><h2>Explore individual sources</h2><p id="target-description"></p>
<div class="controls"><label>Find source <input id="search" placeholder="e.g. J0001" aria-label="Filter source names"></label><label>Source <select id="source"></select></label><label>Example <select id="example"><option value="">Choose an example</option></select></label></div>
<p class="muted">Examples use median-ranked cases, not extreme cases. Warning examples classify individual forecast windows using the saved thresholds; they are not independent flare events or alert episodes.</p>
<div class="controls"><div id="models"></div><label><input type="checkbox" id="warnings">Show threshold decisions</label><label><input type="checkbox" id="errors">Flux uncertainties</label></div><p class="muted" id="summary"></p><div id="plot"></div><p id="coverage" class="muted"></p></section>
<section><h2>Overall performance</h2><p>Lower Brier score is better. Higher ROC-AUC and average precision are better. Within-source AUC averages only sources with both target classes; 0.5 is random ranking. Event metrics, where available, come from the saved evaluation.</p><div class="scroll" id="metrics"></div><div class="charts">__IMAGES__</div></section></main>
<script id="payload" type="application/json">__DATA__</script><script>
const D=JSON.parse(document.getElementById('payload').textContent), el=id=>document.getElementById(id), names=Object.keys(D.sources);
const fmt=x=>x==null?'—':Number(x).toFixed(3), pct=x=>x==null?'—':(100*x).toFixed(1)+'%';
el('target-description').textContent=`Each prediction estimates the chance of ${D.outcome} in the next ${D.horizon} days. Orange target points mark positive forecast windows, and grey points mark negative ones. Dotted vertical lines indicate catalogue onsets when available.`;
el('subtitle').textContent=`${D.split==='known'?'Previously seen sources':D.split==='heldout'?'Held-out sources':D.split} · ${D.horizon}-day ${D.taskName} · ${names.length} sources · ${D.n.toLocaleString()} forecast origins`;
function option(s,v,t){const o=document.createElement('option');o.value=v;o.textContent=t;s.append(o)}
function filter(){const old=el('source').value,q=el('search').value.toLowerCase();el('source').replaceChildren();names.filter(n=>n.toLowerCase().includes(q)).forEach(n=>option(el('source'),n,n));if([...el('source').options].some(o=>o.value===old))el('source').value=old;draw()}
for(const [i,e] of D.examples.entries())option(el('example'),i,`${D.labels[e.model]} — ${e.category} — ${e.source}`);
for(const m of D.models){const l=document.createElement('label'),c=document.createElement('input');c.type='checkbox';c.checked=m!=='pooled';c.dataset.model=m;c.onchange=()=>draw(true);l.style.color=D.colors[m];l.append(c,D.labels[m]);el('models').append(l)}
function axisRef(n,k){return k+(n===1?'':n)}
function layoutAxis(n,k){return k+'axis'+(n===1?'':n)}
function draw(keep=false,focus=null){const source=el('source').value,d=D.sources[source];if(!d){Plotly.purge(el('plot'));el('summary').textContent='No matching sources';el('coverage').textContent='';return}
const selected=[...el('models').querySelectorAll('input:checked')].map(c=>c.dataset.model),flux=!!d.flux, warning=el('warnings').checked;
const n=flux?2:1, target=n+1, wn=target+1, rows=target+(warning?1:0), shapes=[], traces=[];
const trace=(n,obj)=>({...obj,xaxis:axisRef(n,'x'),yaxis:axisRef(n,'y')});
const layout={height:(flux?660:480)+(warning?140:0),margin:{l:100,r:25,t:30,b:60},paper_bgcolor:'white',plot_bgcolor:'white',hovermode:'closest',legend:{orientation:'h',y:1.08},shapes:shapes,uirevision:source+'-'+warning};
const weights=flux?[.38,.42,.20]:[.78,.22];if(warning)weights.push(.27);const sum=weights.reduce((a,b)=>a+b),gap=.045;let top=1;
for(let i=1;i<=rows;i++){const height=weights[i-1]/sum*(1-gap*(rows-1));layout[layoutAxis(i,'y')]={domain:[top-height,top],anchor:axisRef(i,'x'),gridcolor:'#e8ecf0',zeroline:false};layout[layoutAxis(i,'x')]={anchor:axisRef(i,'y'),showticklabels:i===rows,gridcolor:'#e8ecf0',matches:i===1?undefined:'x'};top-=height+gap}
const start=d.t[0],end=d.t.at(-1)+(flux||d.events.length?D.horizon:0);let range=[start-3,end+3];if(keep&&el('plot').layout?.xaxis?.range)range=el('plot').layout.xaxis.range;if(focus!=null)range=[focus-D.horizon,focus+1.25*D.horizon];layout.xaxis.range=range;if(focus!=null)layout.uirevision=source+'-focus-'+focus;
layout[layoutAxis(rows,'x')].title={text:'Time (Modified Julian Date)'};
if(flux){const f=d.flux;traces.push(trace(1,{x:f.t,y:f.v,type:'scatter',mode:'markers',name:'Observed flux',marker:{size:4,color:'#43566a'},error_y:{type:'data',array:f.err||[],visible:el('errors').checked&&!!f.err,thickness:.7},hovertemplate:'MJD %{x:.2f}<br>Flux %{y:.3e}<extra></extra>'}));layout.yaxis.title={text:'Photon flux<br>(ph/cm²/s)'};for(const [a,b] of d.events)shapes.push({type:'rect',xref:'x',yref:'y domain',x0:a,x1:b,y0:0,y1:1,fillcolor:'#D55E00',opacity:.16,line:{width:0},layer:'below'})}
for(const m of selected){const x=[],p=[];for(let i=0;i<d.t.length;i++){if(i&&d.t[i]-d.t[i-1]>D.gap){x.push(null);p.push(null)}x.push(d.t[i]);p.push(d.p[m][i])}traces.push(trace(n,{x,y:p,type:'scatter',mode:'lines+markers',marker:{size:3},line:{color:D.colors[m],width:1.7,dash:['pooled','climatology'].includes(m)?'dash':'solid'},name:D.labels[m],connectgaps:false,hovertemplate:'MJD %{x:.2f}<br>Probability %{y:.1%}<extra>'+D.labels[m]+'</extra>'}));if(warning&&D.thresholds[m]!=null)shapes.push({type:'line',xref:axisRef(n,'x')+' domain',yref:axisRef(n,'y'),x0:0,x1:1,y0:D.thresholds[m],y1:D.thresholds[m],line:{color:D.colors[m],dash:'dot',width:1}})}
Object.assign(layout[layoutAxis(n,'y')],{title:{text:'Predicted probability'},range:[0,1],tickformat:'.0%'});
for(const [a,b] of d.events)shapes.push({type:'line',xref:axisRef(n,'x'),yref:axisRef(n,'y')+' domain',x0:a,x1:a,y0:0,y1:1,line:{color:'#D55E00',dash:'dot',width:1}});
for(const v of [0,1]){const x=d.t.filter((t,i)=>d.y[i]===v);traces.push(trace(target,{x,y:x.map(()=>v),type:'scatter',mode:'markers',name:v?'Positive target':'Negative target',marker:{color:v?'#D55E00':'#8494A0',size:v?6:4},hovertemplate:'MJD %{x:.2f}<br>'+ (v?'Positive target':'Negative target')+'<extra></extra>'}))}
Object.assign(layout[layoutAxis(target,'y')],{title:{text:'Actual target'},range:[-.35,1.35],tickvals:[0,1],ticktext:['No','Yes']});
if(warning){const ms=selected.filter(m=>D.thresholds[m]!=null);for(const [i,m] of ms.entries()){const x=d.t.filter((t,j)=>d.p[m][j]>=D.thresholds[m]);traces.push(trace(wn,{x,y:x.map(()=>i),type:'scatter',mode:'markers',marker:{color:D.colors[m],size:6,symbol:'square'},name:D.labels[m]+' threshold exceeded',showlegend:false,hovertemplate:'MJD %{x:.2f}<br>Threshold '+pct(D.thresholds[m])+'<extra>'+D.labels[m]+'</extra>'}))}Object.assign(layout[layoutAxis(wn,'y')],{title:{text:'Warning windows'},range:[-.6,Math.max(.6,ms.length-.4)],tickvals:ms.map((_,i)=>i),ticktext:ms.map(m=>D.labels[m])})}
if(focus!=null)shapes.push({type:'line',xref:axisRef(n,'x'),yref:'paper',x0:focus,x1:focus,y0:0,y1:1,line:{color:'#222',dash:'dash',width:1}});
el('summary').textContent=`${d.t.length} forecasts · ${d.y.reduce((a,b)=>a+b,0)} positive targets (${pct(d.y.reduce((a,b)=>a+b,0)/d.y.length)})`;
el('coverage').textContent=(flux?'Light curve includes available observations through the final forecast horizon. ':'Light curve unavailable for this source. ')+(D.hasEvents?'Catalogue intervals are retrospective labels. ':'Event catalogue unavailable; actual onset dates are not inferred from binary targets. ')+'Lines break at gaps greater than '+D.gap+' days. No predictions are filled in.';
Plotly.react(el('plot'),traces,layout,{responsive:true,displaylogo:false,toImageButtonOptions:{filename:source+'_forecast',scale:2}})}
el('search').oninput=filter;el('source').onchange=()=>{el('example').value='';draw()};el('warnings').onchange=()=>draw();el('errors').onchange=()=>draw(true);el('example').onchange=()=>{if(el('example').value==='')return;const e=D.examples[+el('example').value];el('search').value='';filter();el('source').value=e.source;el('warnings').checked=e.time_MJD!=null;draw(false,e.time_MJD)};
const table=document.createElement('table'), headers=['Model','Brier','Brier skill','ROC-AUC','Avg. precision','Within-source AUC','Event recall','False alerts/source/year','Median lead (days)'];const head=table.createTHead().insertRow();for(const h of headers){const th=document.createElement('th');th.textContent=h;head.append(th)}for(const r of D.metrics){const row=table.insertRow();for(const v of [D.labels[r.model],fmt(r.brier),pct(r.brier_skill),fmt(r.roc_auc),fmt(r.average_precision),fmt(r.within_source_auc),pct(r.event_recall),fmt(r.false_alerts_per_source_year),fmt(r.median_lead_days)])row.insertCell().textContent=v}el('metrics').append(table);filter();const representative=D.examples.find(e=>e.category==='Median within-source AUC');if(representative){el('source').value=representative.source;draw()}
</script></body></html>'''


def dashboard(folder, sources, models, palette, thresholds, examples, summary, task, horizon, split, gap, has_events):
    payload={'sources':sources,'models':models,'colors':palette,'labels':{m:label(m) for m in models},
             'thresholds':thresholds,'examples':examples,'metrics':json.loads(summary.to_json(orient='records')),
             'taskName':TASK_NAMES[task],'outcome':TASK_OUTCOMES[task],
             'horizon':horizon,'split':split,'n':sum(len(d['t']) for d in sources.values()),'gap':gap,'hasEvents':has_events}
    data=json.dumps(payload,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    images=''.join(f'<a href="{p}"><img src="{p}" alt="{p.replace("_"," ")}"></a>' for p in
                   ['calibration.png','prediction_distributions.png','discrimination.png','within_source_auc.png'])
    (folder/'index.html').write_text(HTML.replace('__PLOTLY__',get_plotlyjs()).replace('__IMAGES__',images).replace('__DATA__',data),encoding='utf-8')


def compare_splits(results, out, dpi):
    for (task, horizon), frames in results.items():
        all_scores=pd.concat(frames,ignore_index=True)
        all_scores.to_csv(out/f'comparison_{task}_{horizon}d.csv',index=False)
        metrics=[('brier_skill','Brier skill vs climatology'),('roc_auc','Overall ROC-AUC'),
                 ('within_source_auc','Mean within-source ROC-AUC'),('event_recall','Event recall'),
                 ('false_alerts_per_source_year','False alerts / source-year'),('median_lead_days','Median warning lead (days)')]
        metrics=[(m,l) for m,l in metrics if m in all_scores and all_scores[m].notna().any()]
        metrics = metrics or [('brier', 'Brier score')]
        fig,axs=plt.subplots((len(metrics)+1)//2,2,figsize=(13,3.5*((len(metrics)+1)//2)),squeeze=False,layout='constrained')
        for ax,(metric,title) in zip(axs.flat,metrics):
            pivot=all_scores.pivot(index='model',columns='split',values=metric)
            pivot.index=[label(m) for m in pivot.index]
            pivot.plot.bar(ax=ax,rot=15,color=['#0072B2','#E69F00','#009E73'][:len(pivot.columns)] if len(pivot.columns)<=3 else None)
            ax.set(title=title,xlabel='');style(ax)
            if metric in ('roc_auc','within_source_auc'): ax.axhline(.5,ls='--',color='.5');ax.set_ylim(0,1)
            if metric=='event_recall': ax.set_ylim(0,1)
            if metric in ('brier_skill','event_recall'):ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.legend(fontsize=8,title=None)
        for ax in list(axs.flat)[len(metrics):]:ax.set_visible(False)
        fig.suptitle(f'{horizon}-day {TASK_NAMES[task]} | comparison across test settings')
        save(fig,out/f'comparison_{task}_{horizon}d.png',dpi)


def main():
    ap=argparse.ArgumentParser(description='Visualise saved flare forecasts without retraining.')
    ap.add_argument('predictions',type=Path,nargs='?',default=Path('forecast-90d'),
                    help='directory or ZIP containing MODEL/SPLIT/predictions.csv')
    ap.add_argument('--out',type=Path,default=Path('forecast-visualisations'))
    ap.add_argument('--light-curves',type=Path,default=Path('cleaned/cleaned_min300.csv'))
    ap.add_argument('--events',type=Path,default=Path('cleaned/flares/events_bayesian-blocks.csv'))
    ap.add_argument('--no-events',action='store_true',help='Do not use the catalogue (e.g. when it differs by horizon)')
    ap.add_argument('--no-light-curves',action='store_true')
    ap.add_argument('--gap-days',type=float,default=9,help='Break forecast lines at longer gaps')
    ap.add_argument('--dpi',type=int,default=170)
    ap.add_argument('--all-sources',action='store_true',help='Save static PNG for every source, not just examples')
    args=ap.parse_args()
    if args.gap_days<=0 or args.dpi<=0:ap.error('gap-days and dpi must be positive')
    runs=load_runs(args.predictions)
    events=None if args.no_events else read_optional(args.events,['source','start_MJD','end_MJD'])
    if events is not None and (not np.isfinite(events[['start_MJD','end_MJD']]).all().all() or (events.end_MJD<events.start_MJD).any()):
        raise ValueError('Invalid event intervals')
    needs_observations = events is not None and any(task != 'onset' for task, _, _ in runs)
    obs = read_optional(args.light_curves, KEY + ['flux']) if needs_observations or not args.no_light_curves else None
    if needs_observations and obs is None:
        print('Light curves unavailable; WATCH and TRIGGER targets will be displayed as saved.')
    args.out.mkdir(parents=True,exist_ok=True)
    links=[]; results=defaultdict(list)
    for (task,h,split),entries in sorted(runs.items()):
        df,models,palette,thresholds,meta=combine(entries)
        safe_split=re.sub(r'[^\w-]','_',split)
        folder=args.out/f'{task}_{h}d_{safe_split}';folder.mkdir(exist_ok=True)
        sources,scores,examples=prepare_sources(df,models,thresholds,obs,events,task,h,not args.no_light_curves)
        scores.to_csv(folder/'per_source_metrics.csv',index=False)
        pd.DataFrame(examples).to_csv(folder/'examples.csv',index=False)
        summary=aggregate(df,models,palette,meta,scores,folder,task,h,split,args.dpi)
        results[task,h].append(summary.assign(split=split))
        dashboard(folder,sources,models,palette,thresholds,examples,summary,task,h,split,args.gap_days,events is not None)
        static=folder/'sources';static.mkdir(exist_ok=True)
        chosen=list(sources) if args.all_sources else sorted({e['source'] for e in examples}) or [next(iter(sources))]
        for s in chosen:
            filename=re.sub(r'[^\w.+-]','_',s)+'.png'
            static_source(s,sources[s],models,palette,task,h,split,static/filename,args.dpi,args.gap_days)
        links.append(f'<li><a href="{folder.name}/index.html">{h}-day {TASK_NAMES[task]} — {html.escape(split)} ({len(sources)} sources)</a></li>')
        print(f'Wrote {folder} ({len(sources)} sources; {len(df):,} forecasts)',flush=True)
    compare_splits(results,args.out,args.dpi)
    comparisons = ''.join(
        f'<p><a href="comparison_{task}_{h}d.png">{h}-day {TASK_NAMES[task]} comparison</a> · '
        f'<a href="comparison_{task}_{h}d.csv">metrics CSV</a></p>'
        for task, h in sorted(results)
    )
    (args.out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Forecast visualisations</title><style>body{font:16px system-ui;max-width:850px;margin:40px auto;padding:20px}li{margin:14px 0}</style><h1>Gamma-ray flare forecast reports</h1><p>Select an experiment to explore the predicted probabilities and actual targets for every source.</p><ul>'+''.join(links)+'</ul><h2>Comparison across experiments</h2>'+comparisons,encoding='utf-8')
    print(f'Open {args.out / "index.html"}')


if __name__=='__main__':
    main()