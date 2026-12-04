"""Exercise the Slurm graph with a fake scheduler; never submit real jobs."""
import os
import fcntl
from pathlib import Path
import subprocess
import sys


def test_full_router_launch_graph_and_duplicate_guard(tmp_path):
    repo=tmp_path/'repo';work=tmp_path/'work';bin_dir=tmp_path/'bin'
    (repo/'.venv/bin').mkdir(parents=True);(repo/'.venv/bin/python').symlink_to(sys.executable)
    work.mkdir();bin_dir.mkdir()
    for name,n in [('selected_runs.csv',1440),('grid_runs.csv',2559),('matched_selections.csv',288)]:
        (work/name).write_text('x\n'+'1\n'*n)
    log=tmp_path/'submitted';counter=tmp_path/'counter'
    fake=bin_dir/'sbatch'
    fake.write_text('#!/bin/bash\nset -e\n'
                    'n=$(cat "$FAKE_COUNTER" 2>/dev/null || echo 100)\n'
                    'n=$((n+1)); echo "$n" > "$FAKE_COUNTER"\n'
                    'printf "%s\\n" "$*" >> "$FAKE_LOG"\n'
                    'echo "$n"\n')
    fake.chmod(0o755)
    env={**os.environ,'PATH':str(bin_dir)+os.pathsep+os.environ['PATH'],
         'FAKE_COUNTER':str(counter),'FAKE_LOG':str(log)}
    script=Path(__file__).resolve().parents[1]/'scripts/launch_replicated_router_analysis.sh'
    cmd=['bash',str(script),str(repo),str(work)]
    with (work/'launch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert subprocess.run(cmd,env=env,capture_output=True).returncode!=0
        assert not log.exists()
    subprocess.run(cmd,env=env,check=True,capture_output=True)
    ids=dict(line.split('\t') for line in (work/'jobids.tsv').read_text().splitlines())
    assert set(ids)=={'meta','docs','grid','tokens','combine','model','docstats','threshold','intervals'}
    jobs=log.read_text().splitlines()
    assert len(jobs)==9 and '--array=0-7%2' in jobs[3]
    assert f"--dependency=afterok:{ids['meta']}" in jobs[3]
    assert f"--dependency=afterok:{ids['tokens']}" in jobs[4]
    assert f"--dependency=afterok:{ids['meta']}:{ids['grid']}:{ids['combine']}" in jobs[5]
    assert f"--dependency=afterok:{ids['docs']}:{ids['combine']}" in jobs[6]
    assert subprocess.run(cmd,env=env,capture_output=True).returncode!=0
    assert len(log.read_text().splitlines())==9
