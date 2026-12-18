from parallel import ROOT,NAMES,ThreadPoolExecutor,subprocess,sys,os
def job(pair):
    name,script=pair
    command=[sys.executable,'-B',script] if script!='pytest' else [sys.executable,'-B','-m','pytest','-p','no:cacheprovider','-q','tests']
    with (ROOT/name/(script+'.log')).open('w',encoding='utf8') as log:
        r=subprocess.run(command,cwd=ROOT/name,env={**os.environ,'LLM_MOCK':'1','PYTHONIOENCODING':'utf-8'},stdout=log,stderr=subprocess.STDOUT)
    print(name,script,r.returncode,flush=True)
    return r.returncode
if __name__=='__main__':
    jobs=[(n,s) for s in sys.argv[1:] for n in NAMES if s!='browser_probe.py' or n==NAMES[0]]
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(job,jobs))
    if any(results):sys.exit(1)
