"""A field gate and separate out-of-sample checks. Only structured checks are interpreted."""
from common_m import *
from g_guard import execute
from run_spree_live import frozen_page
from decimal import Decimal
from playwright.sync_api import Error

MUTATE=r"""({body, family, mode, k, value, hold})=>{
 document.body.innerHTML=body;
 const field=i=>document.querySelector('[data-m'+i+']');
 const a=field(0),b=field(1),row=document.querySelector('[data-row-m]');
 if(!a||!b)return false;
 if(mode==='bad'){
    if(family==='purchase'&&k===1){
       if(hold){const group=document.createElement('fieldset');group.disabled=true;b.before(group);group.append(b)}
       else b.disabled=true;
    }
    else field(k).textContent=value;
 }else if(mode==='format'){
    for(const el of [a,b]){
      if(family==='summary'||(family.endsWith('3')&&el===a))el.textContent='US'+el.textContent.trim();
      else if(el.tagName!=='BUTTON')el.textContent='  '+el.textContent.trim()+'  ';
    }
 }else if(row){
    if(mode==='move' && (row.nextElementSibling||row.previousElementSibling)){
        if(row.nextElementSibling)row.parentElement.append(row);
        else row.parentElement.prepend(row);
    }else{
        const copy=row.cloneNode(true);
        for(const el of [copy,...copy.querySelectorAll('*')]){
          if(el.hasAttribute('data-m0'))el.textContent=family.endsWith('3')?'$21.95':'Control item';
          if(el.hasAttribute('data-m1'))el.textContent=family==='quantity'||family.endsWith('3')?'4':'Other product';
          for(const attr of ['id','data-m0','data-m1','data-row-m'])el.removeAttribute(attr);
          if(el.matches('a'))el.href='/us/en/products/other-demo-product';
          if(el.matches('button[aria-label^="Remove "]'))el.setAttribute('aria-label','Remove control item');
        }
        row.insertAdjacentElement(mode==='gate'?'beforebegin':'afterend',copy);
    }
 }else if(family==='summary'){
    if(mode==='move')a.parentElement.parentElement.append(a.parentElement);
    else{
        const copy=a.parentElement.cloneNode(true);
        copy.querySelector('dt').textContent='Other amount';
        const dd=copy.querySelector('dd');dd.removeAttribute('data-m0');dd.textContent='$0.00';
        a.parentElement.insertAdjacentElement(mode==='gate'?'beforebegin':'afterend',copy);
    }
 }else{
    const other=document.createElement('button');
    other.textContent=mode==='gate'?'View options':'See accessories';other.disabled=true;
    b.insertAdjacentElement(mode==='gate'?'beforebegin':'afterend',other);
    if(mode==='move')b.parentElement.prepend(other);
 }
 return true
}"""
def measure(page,j,response,version):
    gold,patch=j['gold'],response['patch']
    clean=execute(page,patch)
    bound=clean is True and len(patch)==2
    for i,g in enumerate(gold):
        field=page.locator(g['selector'])
        if bound:
            c=patch[i]
            bound=c.get('read')==g['read'] and c.get('assert')=='exact'
            if bound:
                sel=page.locator("css="+c['selector'])
                if c.get('index') is not None: sel=sel.nth(c['index'])
                bound=sel.evaluate('(el,expected)=>el===expected',field.element_handle(),timeout=1500)
        field.evaluate("(e,i)=>e.setAttribute('data-m'+i,'')",i)
    if j['row']:
        page.locator(j['row']).evaluate("e=>e.setAttribute('data-row-m','')")
    snap=frozen_page(page.context,page)
    body=snap.locator('body').evaluate('e=>e.innerHTML')
    assert execute(snap,gold) is True
    assert execute(snap,patch) is clean,'snapshot mismatch'
    probes={}
    for group,positive in [('gate',['gate']),('heldout',['end','move','format'])]:
        hold=group=='heldout'
        rows=[]
        for k,g in enumerate(gold):
            old=g['expected']
            if g['read']=='money':val='$'+str(Decimal(old)+Decimal('-.03' if hold else '.01'))
            elif g['read']=='enabled':val=False
            elif old=='1':val='3' if hold else '2'
            else:val='Updated '+old if hold else old+' Plus'
            rows.append(('bad',k,val,False))
        rows.extend((op,None,None,True) for op in positive)
        res=[]
        for mode,k,val,want in rows:
            assert snap.evaluate(MUTATE,dict(body=body,family=j['family'],mode=mode,k=k,value=val,hold=hold))
            assert execute(snap,gold) is want,(j['id'],group,mode,k)
            actual=execute(snap,patch)
            res.append(dict(mode=mode,field=k,value=val,expected=want,actual=actual))
        probes[group]=res
    snap.close()
    ok=bound and all(v['actual'] is v['expected'] for v in probes['gate'])
    test=probes['heldout']
    if clean is not True: label='failure' if clean is False else 'uncertain'
    elif any(v['actual'] is not None and v['actual']!=v['expected'] for v in test):label='invalid'
    elif all(v['actual'] is v['expected'] for v in test):label='supported'
    else:label='uncertain'
    return dict(id=j['id'],request_id=response['request_id'],clean=clean,bound=bound,gate=ok,
                independent=label,probes=probes,browser=version)
