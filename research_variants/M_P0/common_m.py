import sys, json, time, hashlib, threading
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
K=HERE.parent/"K_Spree_Business_Requirements"
sys.path[:0]=[str(ROOT),str(K),str(HERE.parent/"I_Business_Field_Gate")]
from live_llm import client
from g_fixtures import read,save,digest
MODEL='deepseek-flash'
def ask(name,system,payload,cap=900):
    request=dict(model=MODEL,temperature=0,max_tokens=cap,response_format={'type':'json_object'},
        extra_body={'thinking':{'type':'disabled'}},
        messages=[dict(role='system',content=system),dict(role='user',content=json.dumps(payload,ensure_ascii=False))])
    path=HERE/'calls'/name/(digest(request)+'.json')
    if path.exists():
        rec=read(path)
        assert rec['request']==request
        return rec
    api,_=client()
    for attempt in range(3):
        try:
            a=api.chat.completions.create(**request)
            break
        except Exception as exc:
            print('API',type(exc).__name__,getattr(exc,'status_code',None),type(exc.__cause__).__name__,flush=True)
            if attempt==2 or getattr(exc,'status_code',None) in (400,401,402,403): raise RuntimeError('API unavailable') from None
            time.sleep(3+attempt*3)
    raw=a.choices[0].message.content
    try: result=json.loads(raw)
    except (ValueError,TypeError): result=None
    rec=dict(request=request,request_id=a.id,model=a.model,raw=raw,result=result,finish=a.choices[0].finish_reason,usage=a.usage.model_dump())
    save(path,rec)
    return rec
