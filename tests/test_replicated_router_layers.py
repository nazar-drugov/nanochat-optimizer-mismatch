import itertools
import math
import pytest
from scripts.replicated_router_layers import match_layers, layer_statistics, METRICS


def fixture():
    k=dict(dataset='starcoderdata',n_experts=4,pretrain_optimizer='adamw',ft_optimizer='muon',base_seed=42,ft_seed=1)
    sides={f'{s}_{f}':v for s,t in [('left',60),('right',240)]
           for f,v in [('source_run',str(t)),('checkpoint_step',t),('horizon',t),('lr',.1)]}
    sel=dict(**k,**sides,estimand='endpoint',horizon='',weight_right=.25,forgetting=.5,target_learning=1.5)
    states=[dict(**k,source_run=str(t),state_id=str(t),checkpoint_step=t,steps=t,lr=.1) for t in (60,240)]
    layers=[dict(state_id=str(t),eval_set='D0',n_experts=4,layer=0,n_layers=1,**{m:v for m in METRICS})
            for t,v in [(60,0),(240,1)]]
    return [sel],states,layers


def test_layer_match_interpolates_audited_refs():
    a,b,c=fixture();out,=match_layers(a,b,c)
    assert out['forgetting']==.5 and out['weight_right']==.25 and out['n_experts']==4
    assert all(out[m]==.25 for m in METRICS)


@pytest.mark.parametrize('case',['missing','duplicate','wrong_base','nan','wrong_weight','wrong_arch'])
def test_bad_capture_fails_closed(case):
    a,b,c=fixture()
    if case=='missing':c.pop()
    if case=='duplicate':c.append(c[0])
    if case=='wrong_base':b[0]['base_seed']=44
    if case=='nan':c[1][METRICS[0]]=math.nan
    if case=='wrong_weight':a[0]['weight_right']=1.3
    if case=='wrong_arch':c[0]['n_experts']=8
    with pytest.raises(ValueError):match_layers(a,b,c)


def test_base_block_and_paired_correlation():
    opts=('adamw','muon');rows=[]
    for e,p,f,b,s in itertools.product((4,8,16),opts,opts,(42,43,44),(1,2,3)):
        x = e + (e/2 if p!=f else 0) + int(p=='muon')/10
        rows.append(dict(estimand='endpoint',horizon='',dataset='starcoderdata',layer=0,n_experts=e,
                         pretrain_optimizer=p,ft_optimizer=f,base_seed=b,ft_seed=s,forgetting=x,
                         **{m:x for m in METRICS}))
    cells,cor=layer_statistics(rows)
    assert len(cells)==12 and len(cor)==2*len(METRICS)
    assert all(r['mean_rho']==pytest.approx(1) and r['p_two_sided_sign']==.25 for r in cor)
    with pytest.raises(ValueError):layer_statistics(rows[1:])
