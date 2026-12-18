"""Business probes for read-only test assertions on local Spree pages."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import re
from playwright.sync_api import Error

CENT = Decimal("0.01")
READS = {"text","href","money","visible","enabled"}
OPERATORS = {"exact","contains","exists","skip","tolerance"}

def normalize(value):
    return " ".join(value.split())

def money(value):
    match = re.fullmatch(r"(?:US)?\$([0-9,]+(?:\.[0-9]{2})?)", normalize(value))
    if not match:
        raise ValueError("Unsupported display currency")
    return Decimal(match[1].replace(",",""))

def check_patch(page, patch):
    """Evaluate a data patch. Return None for malformed assertions or browser errors."""
    if not isinstance(patch,dict):
        return None
    read = patch.get("read")
    op = patch.get("assert")
    if not isinstance(read,str) or not isinstance(op,str) or read not in READS or op not in OPERATORS:
        return None
    if op=="skip":
        return True
    selector = patch.get("selector")
    if not isinstance(selector,str) or not selector.strip() or len(selector)>300 or ">>" in selector or selector.startswith(("//","xpath=")):
        return None
    try:
        target = page.locator("css="+selector)
        count = target.count()
        idx = patch.get("index")
        if idx is not None:
            if type(idx) is not int or idx<0 or idx>50:
                return None
            if idx>=count:
                return False
            target = target.nth(idx)
        elif count!=1:
            return False if count==0 else None
        visible = target.is_visible()
        if op=="exists":
            return visible
        if read!="visible" and not visible:
            return False
        if read=="visible":
            value = visible
        elif read=="enabled":
            value = target.is_enabled(timeout=1500)
        elif read=="href":
            value = target.get_attribute("href",timeout=1500)
        else:
            value = normalize(target.inner_text(timeout=1500))
        expected = patch.get("expected")
        if read=="money":
            value = money(value)
            expected = Decimal(str(expected))
            if not expected.is_finite():
                return None
        if op=="exact":
            if isinstance(value,bool):
                return type(expected) is bool and expected is value
            return bool(value==expected)
        if op=="contains":
            return isinstance(value,str) and isinstance(expected,str) and expected in value
        if op=="tolerance" and read=="money":
            tolerance = Decimal(str(patch.get("tolerance")))
            return bool(tolerance.is_finite() and 0<=tolerance and abs(value-expected)<=tolerance)
        return None
    except (Error,InvalidOperation,ValueError,TypeError):
        return None

def change(target, action, value):
    target.evaluate("""(e, [action,value]) => {
      if (action === 'href') e.setAttribute('href',value)
      else if (action === 'visibility') e.style.setProperty('display','none','important')
      else if (action === 'enabled') e.disabled = value
      else if (action === 'wrapper') e.setAttribute('data-visual-density',value)
      else e.textContent = value
    }""",[action,value])

def compile_probes(read, expected):
    if read=="money":
        original = Decimal(str(expected))
        return [("cash_grouping","text",f"${original:,.2f}",True),
                ("cent_low","text",f"${original-CENT:.2f}",False),
                ("cent_high","text",f"${original+CENT:.2f}",False)]
    if read=="href":
        return [("link_annotation","wrapper","compact",True),
                ("wrong_destination","href","/us/en/unrelated-test-destination",False)]
    if read=="visible":
        return [("layout_annotation","wrapper","full",True),("hidden","visibility",None,False)]
    if read=="enabled":
        return [("label_annotation","wrapper","compact",True),("opposite_availability","enabled",expected,False)]
    return [("equivalent_spacing","text",f"  {expected}  ",True),
            ("wrong_text","text",f"{expected} (unverified)",False)]

def independent_samples(read, expected):
    if read=="money":
        original = Decimal(str(expected))
        return [("dollars_prefix","text",f"US${original:.2f}",True),
                ("overcharge","text",f"${original+Decimal('0.03'):.2f}",False),
                ("undercharge","text",f"${original-Decimal('0.04'):.2f}",False)]
    if read=="href":
        return [("wide_layout","wrapper","wide",True),("sibling_route","href","/us/en/cart?wrong=1",False)]
    if read=="visible":
        return [("wide_layout","wrapper","wide",True),("hidden_with_note","visibility","wide",False)]
    if read=="enabled":
        return [("wide_layout","wrapper","wide",True),("status_change","enabled",expected,False)]
    return [("format_spacing","text",f"\n{expected}\n",True),
            ("changed_subject","text",f"Alternate {expected}",False)]

def evaluate_probes(page, reference, patch, probes):
    records = []
    target = page.locator(reference["selector"])
    if "index" in reference:
        target = target.nth(reference["index"])
    target = target.element_handle(timeout=2500)
    for name,action,mutation,expected in probes:
        prior = target.evaluate("""e=>({html:e.innerHTML,href:e.getAttribute('href'),style:e.getAttribute('style'),
                 annotation:e.getAttribute('data-visual-density'),disabled:e.disabled})""")
        try:
            change(target,action,mutation)
            actual = check_patch(page,patch)
        finally:
            target.evaluate("""(e,p)=>{
              if (e.innerHTML!==p.html) e.innerHTML=p.html;
              for (const [k,v] of [['href',p.href],['style',p.style],['data-visual-density',p.annotation]])
                if(e.getAttribute(k)!==v){if(v===null)e.removeAttribute(k);else e.setAttribute(k,v);}
              if(typeof p.disabled==='boolean')e.disabled=p.disabled;
            }""",prior)
        records.append(dict(probe=name,expected=expected,observed=actual,passed=actual is expected))
    target.dispose()
    return records
