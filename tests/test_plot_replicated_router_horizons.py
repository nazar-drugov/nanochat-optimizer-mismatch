from collections import defaultdict
import csv
import gzip
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np
import pytest

from scripts import plot_replicated_router_horizons as p


ROOT = Path(__file__).resolve().parents[1] / p.ROOT
OUT = ROOT / 'horizon-diagnostics'


def interval(start, end, a, status='measured'):
    return dict(prev_step=start, checkpoint_step=end,
                interval_steps=end-start, adjacent_flip_fraction=a, status=status)


def test_interval_estimands_and_invalid_intervals():
    rows = [interval(0, 2, .9), interval(2, 8, .12), interval(8, 60, .24)]
    out = p.interval_values(rows, 60)
    assert out['adjacent_mean'] == pytest.approx(.18)
    assert out['adjacent_per_step'] == pytest.approx(.36/58)
    assert out['n_adjacent_intervals'] == 2
    assert out['mean_interval_steps'] == 29
    for bad in ([rows[0],rows[-1]], rows[:-1], [*rows,rows[-1]],
                [rows[0],interval(2,8,.12,'unavailable'),rows[-1]]):
        with pytest.raises(ValueError):
            p.interval_values(bad,60)
    with pytest.raises(ValueError):
        p.interval_values([interval(0,2,0,'structural_zero'),
                           interval(2,60,.1,'structural_zero')],60)


def test_route_reduction_verification():
    ep=dict(state_id='abc',horizon=60,n_experts=4,displacement=.3,maxvio=.1,load_tv=.05)
    route=dict(eval_set='D0',state_id='abc',checkpoint_step='60',n_experts='4',
               displacement_fraction='.3',maxvio='.1',load_tv_base='.05')
    assert p.verify_hard_routes([ep],[route])==dict.fromkeys(p.SCALAR_FIELDS,0.)
    with pytest.raises(ValueError):
        p.verify_hard_routes([ep],[dict(route,load_tv_base='.1')])


def load_numeric(path):
    result=[]
    for row in p.read_csv(path):
        for k in ('n_experts','base_seed','ft_seed','horizon'):
            if k in row and row[k]!='matched_learning':
                row[k]=int(row[k])
        for m in (*p.METRICS,'forgetting','F_route','F_fixed','learning','chi1'):
            if m in row:
                row[m]=float(row[m])
        result.append(row)
    return result


def test_exported_endpoint_and_matched_metrics_against_saved_evidence():
    runs=load_numeric(OUT/'run_horizon_metrics.csv')
    assert len(runs)==1440
    selected={r['run_id']:r for r in p.read_csv(ROOT/'selected_runs.csv')}
    by_run=defaultdict(list)
    with gzip.open(ROOT/'interval-export.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            if r['eval_set']=='D0' and int(r['prev_step'])>0:
                by_run[r['run_id']].append(r)
    assert len(by_run)==len(selected)==len(runs)
    index={}
    for r in runs:
        s=selected[r['run_id']]
        assert p.identity(r)==p.identity(s)
        assert r['horizon']==int(s['steps'])
        assert r['forgetting']==pytest.approx(float(s['forgetting']),abs=1e-12)
        v=by_run[r['run_id']]
        a=[float(x['adjacent_flip_fraction']) for x in v]
        elapsed=sum(int(x['checkpoint_step'])-int(x['prev_step']) for x in v)
        assert r['adjacent_mean']==pytest.approx(mean(a),abs=1e-12)
        assert r['adjacent_per_step']==pytest.approx(sum(a)/elapsed,abs=1e-12)
        index[p.identity(r),r['horizon']]=r
    assert len(index)==1440
    minima={p.identity(r):r for r in p.read_csv(ROOT/'model/matched_learning_minima.csv')
            if r['scope']=='all_completed' and r['primary']=='True'}
    matched=load_numeric(OUT/'run_matched_learning_metrics.csv')
    assert len(matched)==len(minima)==288
    for r in matched:
        k=p.identity(r)
        m=minima[k]
        a,b=index[k,int(m['left_axis'])],index[k,int(m['right_axis'])]
        w=float(m['interpolation_weight'])
        assert r['left_state_id']==a['state_id'] and r['right_state_id']==b['state_id']
        for metric in (*p.METRICS,'forgetting','F_route','F_fixed'):
            assert r[metric]==pytest.approx((1-w)*a[metric]+w*b[metric],abs=1e-12)
        for metric,field in p.SCALAR_FIELDS.items():
            assert r[metric]==pytest.approx(float(m[field]),abs=1e-12)
        assert r['F_route']+r['F_fixed']==pytest.approx(float(m['forgetting']),abs=1e-9)


def test_base_ratios_contrasts_and_centered_correlation():
    a=load_numeric(OUT/'run_horizon_metrics.csv')
    b=load_numeric(OUT/'run_matched_learning_metrics.csv')
    bases=p.base_means(a)+p.base_means(b)
    assert len(bases)==576
    for r in bases:
        assert r['chi1']==pytest.approx(r['F_route']/r['forgetting'])
    pairs=p.paired_rows(bases)
    assert len(pairs)==288
    ix={(r['dataset'],r['n_experts'],r['pretrain_optimizer'],r['base_seed'],r['horizon'],
         r['ft_optimizer']):r for r in bases}
    for r in pairs:
        k=tuple(r[x] for x in ('dataset','n_experts','pretrain_optimizer','base_seed','horizon'))
        matched=ix[(*k,r['pretrain_optimizer'])]
        switched=ix[(*k,'muon' if r['pretrain_optimizer']=='adamw' else 'adamw')]
        for m in p.METRICS:
            assert r[m]==pytest.approx(switched[m]-matched[m],abs=1e-12)
    for row in p.contrast_overview(pairs):
        subset=[r[row['metric']] for r in pairs if r['n_experts']!=1
                and r['dataset']==row['dataset'] and r['pretrain_optimizer']==row['pretrain_optimizer']
                and (r['horizon']=='matched_learning')==(row['scope']=='matched_learning')]
        x=np.tile([0,1],len(subset))
        y=np.array([v for d in subset for v in (-d/2,d/2)])
        assert row['paired_centered_r']==pytest.approx(np.corrcoef(x,y)[0,1],abs=1e-12)
        assert row['positive']==sum(v>0 for v in subset)


def test_all_figures_include_correct_panel_series_and_signed_replay(monkeypatch):
    a=load_numeric(OUT/'run_horizon_metrics.csv')
    b=load_numeric(OUT/'run_matched_learning_metrics.csv')
    eb,mb=p.base_means(a),p.base_means(b)
    es,ms=p.summaries(eb),p.summaries(mb)
    names=[]
    def inspect(fig,out,name):
        names.append(name)
        d=next(d for d in p.DATASETS if name.endswith(d))
        if name.startswith('chi1'):
            assert len(fig.axes)==4
            for e,ax in zip(p.EXPERTS,fig.axes):
                points=[c for c in ax.collections if type(c).__name__=='PathCollection']
                assert len(points)==12
                rows=sorted((r for r in mb if r['dataset']==d and r['n_experts']==e),
                            key=lambda r:(p.PAIRS.index((r['pretrain_optimizer'],r['ft_optimizer'])),r['base_seed']))
                np.testing.assert_allclose([c.get_offsets()[0,1] for c in points],
                                           [100*r['chi1'] for r in rows])
        else:
            adj=name.startswith('adjacent_instability')
            metrics=('adjacent_mean','adjacent_per_step') if adj else (name.split('_vs_horizon')[0],)
            assert len(fig.axes)==3*len(metrics)
            for (e,m),ax in zip(((e,m) for e in p.EXPERTS if e>1 for m in metrics),fig.axes):
                assert ax.get_title().split(' · ')[0]==f'E = {e}'
                assert len(ax.containers)==4
                for pair,c in zip(p.PAIRS,ax.containers):
                    line=c.lines[0]
                    assert line.get_color()==p.pair_style(pair)['color']
                    assert line.get_linestyle()==p.pair_style(pair)['ls']
                    np.testing.assert_array_equal(line.get_xdata(),p.LONG_LENGTHS[d])
                    rows=sorted((r for r in es if (r['dataset'],r['n_experts'],r['pretrain_optimizer'],r['ft_optimizer'])
                                 ==(d,e,*pair)),key=lambda r:r['horizon'])
                    scale=100 if m=='adjacent_per_step' else 1
                    np.testing.assert_allclose(np.asarray(line.get_ydata(),float),[scale*r[m+'_mean'] for r in rows])
                    np.testing.assert_allclose(c.lines[2][0].get_segments(),
                        [[[r['horizon'],scale*(r[m+'_mean']-r[m+'_sd'])],
                          [r['horizon'],scale*(r[m+'_mean']+r[m+'_sd'])]] for r in rows])
        plt.close(fig)
    monkeypatch.setattr(p,'save',inspect)
    p.horizon_plots(es,OUT)
    p.replay_plots(mb,ms,OUT)
    assert len(names)==10


def test_matched_contrast_plot_has_correct_directions_and_values(monkeypatch):
    b=p.base_means(load_numeric(OUT/'run_matched_learning_metrics.csv'))
    contrasts=p.contrast_summaries(p.paired_rows(b))
    def inspect(fig,out,name):
        assert name=='matched_learning_router_contrasts'
        assert len(fig.axes)==10
        for (d,m),ax in zip(((d,m) for d in p.DATASETS for m in p.METRICS),fig.axes):
            assert len(ax.containers)==2
            for pair,c in zip((('adamw','muon'),('muon','adamw')),ax.containers):
                rows=sorted((r for r in contrasts if r['dataset']==d and r['metric']==m
                             and r['pretrain_optimizer']==pair[0] and r['n_experts']!=1),
                            key=lambda r:r['n_experts'])
                scale=1 if m=='maxvio' else 100
                line=c.lines[0]
                np.testing.assert_array_equal(line.get_xdata(),[4,8,16])
                np.testing.assert_allclose(np.asarray(line.get_ydata(),float),
                                           [scale*r['mean'] for r in rows])
                assert line.get_color()==p.pair_style(pair)['color'] and line.get_linestyle()=='--'
                np.testing.assert_allclose(c.lines[2][0].get_segments(),
                    [[[r['n_experts'],scale*(r['mean']-r['sd'])],
                      [r['n_experts'],scale*(r['mean']+r['sd'])]] for r in rows])
        plt.close(fig)
    monkeypatch.setattr(p,'save',inspect)
    p.matched_contrast_plot(contrasts,OUT)
