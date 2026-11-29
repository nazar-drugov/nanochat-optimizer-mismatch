from pathlib import Path
from collections import Counter
from scripts.router_mechanism_cohort import current_cohorts, key


def test_current_cohort_coverage():
    selected,grid = current_cohorts(Path(__file__).resolve().parents[1])
    assert len(selected)==528
    assert Counter(r['n_experts'] for r in selected)=={'1':72,'4':72,'8':312,'16':72}
    assert len({key(r) for r in selected})==len(selected)
    assert len({(key(r),r['lr']) for r in grid})==len(grid)
    assert {r['base_seed'] for r in grid}=={'42'}
    assert {r['ft_seed'] for r in selected}=={'1','2','3'}
    assert Counter(r['n_experts'] for r in grid)=={'1':405,'4':414,'8':690,'16':414}
