import itertools
import math
import pytest

from scripts.replicated_router_summary import (DATASETS,EXPERTS,OPT,BASES,FT_SEEDS,TARGET,KEY,ROUTER,
    merge_minima, summarize_cells, paired_rows, summarize_pairs, correlations)


def fixture():
    end=[];mech=[]
    for d,e,p,f,b,s in itertools.product(DATASETS,EXPERTS,OPT,OPT,BASES,FT_SEEDS):
        k=dict(zip(KEY,(d,e,p,f,b,s)))
        target=TARGET[d]
        F=.1*e+.01*(b-42)+.001*s+(e/100 if p!=f else 0)+(.005 if p=="muon" else 0)
        R=0. if e==1 else F*.1
        end.append(dict(k,target_learning=target,forgetting=F,actual_learning=target,
                        left_horizon=60,right_horizon=240,weight_right=.5,left_lr=.0001,right_lr=.0002,
                        cohort="three_bases_five_horizons",estimand="endpoint"))
        m=dict(k,scope="all_completed",target=target,supported="True",n_endpoints=5,forgetting=F,
               learning=target,left_axis=60,right_axis=240,interpolation_weight=.5,
               left_state_id="a",right_state_id="b",F_route=R,F_fixed=F-R,left_lr=.0001,right_lr=.0002,
               included_horizons="60;240;960;1920;3200" if d=="starcoderdata" else "60;240;720;1920;3200")
        m.update({field:F for field in ROUTER})
        mech.append(m)
    return end,mech


def test_complete_replicated_summary_hierarchy():
    a,b=fixture();rows=merge_minima(a,b)
    assert len(rows)==288
    cells=summarize_cells(rows);pairs=paired_rows(rows);paired=summarize_pairs(pairs)
    assert len(pairs)==144
    r=next(r for r in cells if r["dataset"]=="starcoderdata" and r["n_experts"]==4 and
           r["pretrain_optimizer"]==r["ft_optimizer"]=="adamw" and r["metric"]=="forgetting")
    assert r["mean"]==pytest.approx(.412) and r["sd"]==pytest.approx(.01)
    q=next(r for r in paired if r["dataset"]=="starcoderdata" and r["n_experts"]==4 and
           r["pretrain_optimizer"]=="adamw" and r["metric"]=="forgetting")
    assert q["mean"]==pytest.approx(.04) and q["positive_bases"]==3 and q["p_two_sided_sign"]==.25
    assert not any(r["n_experts"]==1 and r["metric"] in ROUTER for r in cells)
    c=correlations(rows,pairs)
    assert all(r["mean"]==pytest.approx(1.) for r in c)
    assert all(r["n_bases"]==3 and r["p_two_sided_sign"]==.25 for r in c)


def test_missing_soft_metric_is_not_silently_pooled():
    a,b=fixture()
    field="d0_soft_tv_base_current_mean"
    for r in b:
        if r["n_experts"]==8:r[field]=""
    rows=merge_minima(a,b)
    c=correlations(rows,paired_rows(rows))
    for r in c:
        if r["metric"]==field:
            assert math.isnan(r["mean"]) and r["n_bases"]==0
            assert r["base_42_conditions"]==(8 if r["scope"]=="absolute_F" else 4)


@pytest.mark.parametrize("defect",["missing","F","weight","replay","horizons","lr"])
def test_disagreements_fail_closed(defect):
    a,b=fixture()
    if defect=="missing":b.pop()
    elif defect=="F":b[0]["forgetting"]+=1
    elif defect=="weight":b[0]["interpolation_weight"]=.4
    elif defect=="replay":b[0]["F_route"]=1.
    elif defect=="horizons":b[0]["included_horizons"]="60;240;720;1920;3200"
    else:b[0]["right_lr"]*=2
    with pytest.raises(ValueError):
        merge_minima(a,b)


def test_atomic_completed_summary_can_resume_but_not_reuse_changed_output(tmp_path):
    from scripts.replicated_router_summary import run
    from scripts.router_mechanism_model import write_csv
    a,b=fixture();endpoint=tmp_path/'endpoint.csv';mechanism=tmp_path/'mechanism.csv';out=tmp_path/'out'
    write_csv(endpoint,a);write_csv(mechanism,b)
    run(endpoint,mechanism,out)
    first=(out/'provenance.json').read_bytes()
    run(endpoint,mechanism,out)
    assert (out/'provenance.json').read_bytes()==first
    (out/'matched_router_cells.csv').write_text('bad')
    with pytest.raises(ValueError,match='existing router summary'):
        run(endpoint,mechanism,out)
