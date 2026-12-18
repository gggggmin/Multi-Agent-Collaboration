"""Launch three independent workers. Fail the run if any worker fails."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess,sys,os
ROOT=Path(__file__).resolve().parent
NAMES=('A_PPO_Local','B_RAG','C_BC_PPO')
def worker(name):
    with (ROOT/name/'run.log').open('w',encoding='utf8') as log:
        status=subprocess.run([sys.executable,'-B','-u','run_direction.py'],cwd=ROOT/name,
            env={**os.environ,'PYTHONIOENCODING':'utf-8','LLM_MOCK':'1'},stdout=log,stderr=subprocess.STDOUT)
    print(name,status.returncode,flush=True)
    return status.returncode
if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=3) as pool:
        codes=list(pool.map(worker,NAMES))
    if any(codes):sys.exit(1)
    subprocess.run([sys.executable,'-B','extra.py','stress.py','variant_pipeline.py',
                    'browser_probe.py','pytest','verify_models.py'],cwd=ROOT,check=True)
    if (ROOT/'compare.py').exists():
        subprocess.run([sys.executable,'-B','compare.py'],cwd=ROOT,check=True)
