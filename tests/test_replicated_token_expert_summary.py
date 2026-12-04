import math
import pytest
from scripts.replicated_token_expert_summary import terminal_summary, matched_diagnostics, DIAGNOSTICS
from scripts.router_mechanism_original_horizons import METRICS, OUTCOMES


def test_terminal_no_partial_population_or_unequal_interval():
    rows=[dict(dataset='wikitext103',n_experts='4',steps='60',eval_set='D1',pretrain_optimizer='adamw',ft_optimizer='muon',
               base_seed=str(b),ft_seed=str(s),hard_routes=int(b!=44),interval_steps='6',
               **{m:float(b) if b!=44 else math.nan for m in (*METRICS,*OUTCOMES)})
          for b in (42,43,44) for s in (1,2,3)]
    r,=terminal_summary(rows);assert r['n_hard_route_seeds']==6 and r['forgetting_n_bases']==2 and math.isnan(r['forgetting_mean'])
    with pytest.raises(ValueError):terminal_summary(rows[:-1])
    rows[-1]['interval_steps']='8'
    with pytest.raises(ValueError):terminal_summary(rows)


def test_diagnostic_match_is_exact_and_fails_wrong_lr():
    common=dict(dataset='starcoderdata',n_experts=4,pretrain_optimizer='adamw',ft_optimizer='muon',base_seed=42,ft_seed=1)
    sides={f'{s}_{f}':v for s,t in [('left',60),('right',240)] for f,v in [('source_run',str(t)),('checkpoint_step',str(t)),('horizon',t),('lr',.1)]}
    selection=dict(**common,**sides,weight_right=.25,estimand='endpoint',horizon='',forgetting=.5)
    states=[dict(**common,source_run=str(t),state_id=str(t),checkpoint_step=str(t),steps=t,lr=.1) for t in (60,240)]
    diag=[dict(state_id=str(t),eval_set='D0',**{m:v for m in DIAGNOSTICS}) for t,v in [(60,0),(240,1)]]
    r,=matched_diagnostics([selection],states,diag);assert all(r[m]==.25 for m in DIAGNOSTICS)
    states[1]['lr']=.2
    with pytest.raises(ValueError):matched_diagnostics([selection],states,diag)
