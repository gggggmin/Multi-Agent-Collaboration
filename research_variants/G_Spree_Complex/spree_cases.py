"""New Spree test issues, with one mutation per independent page check."""
from urllib.parse import quote

BASE = "http://127.0.0.1:3001/us/en"

CATALOG = ("toaster","Blender","Kettle","Air Fryer","Coffee","Espresso")
# Public sample catalog prices checked against the rendered controls before collecting.
PRODUCTS = [
    ("drip-coffee-maker","Drip Coffee Maker 1.5L","89.99"),
    ("digital-air-fryer-4l","Digital Air Fryer 4.2L","119.99"),
    ("digital-air-fryer-6l","Digital Air Fryer 6.2L","179.99"),
    ("dual-basket-air-fryer","Dual Basket Air Fryer 8L","249.99"),
    ("high-speed-blender","High Speed Blender 2.0L","199.99"),
    ("personal-blender","Personal Blender 600ml","49.99"),
    ("electric-kettle-1-7l","Electric Kettle 1.7L","44.99"),
    ("temperature-control-kettle","Temperature Control Kettle 1.7L","79.99"),
    ("2-slice-toaster","2-Slice Toaster","39.99"),
    ("4-slice-toaster","4-Slice Toaster","64.99"),
]

def canonical(selector,read,expected,index=None):
    patch = {"selector":selector,"read":read,"assert":"exact","expected":expected}
    if index is not None:
        patch["index"]=index
    return patch

def scenarios():
    cases = []
    for query in CATALOG:
        route = "/products?q="+quote(query)
        title = f'Search results for "{query}"'
        cases.append(("catalog",route,canonical("main h1","text",title),
                      "The catalog heading displays the complete exact search query.",None))
    for slug,name,price in PRODUCTS[:8]:
        route = "/products/"+slug
        cases.append(("product",route,canonical("main span.text-3xl.font-bold","money",price),
                      f"The primary USD price for {name} equals {price} to the cent.",None))
    account = [
        ("","form #email","visible",True,"The email input is visible in the guest sign-in form."),
        ("","form #password","visible",True,"The password input is visible in the guest sign-in form."),
        ("","form button[type='submit']","text","Sign In","Sign-in submit button states Sign In exactly."),
        ("/register","form #firstName","visible",True,"The create-account form shows the first name field."),
        ("/register","form #passwordConfirmation","visible",True,"Registration shows the confirm password field."),
        ("/register","form button[type='submit']","text","Create Account","Registration submit button states Create Account exactly."),
        ("/forgot-password","form button[type='submit']","text","Send reset link","Password reset button states Send reset link exactly."),
        ("/forgot-password","form #email","visible",True,"The password reset form has a visible email input."),
    ]
    for sub,sel,read,expected,requirement in account:
        cases.append(("account","/account"+sub,canonical("main "+sel,read,expected),requirement,None))
    for slug,name,_ in PRODUCTS[4:]:
        setup = "/products/"+slug
        cases.append(("cart","/cart",canonical("main h3.truncate","text",name),
                      f"A cart with one item displays the exact line-item name {name}.",setup))
    counters = {}
    for family,route,ref,requirement,setup in cases:
        i = counters.get(family,0)
        counters[family]=i+1
        case_id = f"{family}-{i+1:02d}"
        fault = i%3
        broken = ref.copy()
        if fault==0 or ref["read"]=="visible":
            broken["selector"] = f'main [data-retired-test-id="{case_id}"]'
            broken.pop("index",None)
            category = "locator"
        elif fault==1:
            broken["expected"] = "0.00" if ref["read"]=="money" else "legacy fixture value"
            category = "assertion"
        else:
            broken["selector"] = f'div[data-previous-layout="{case_id}"]'
            broken.pop("index",None)
            broken["expected"] = "0.00" if ref["read"]=="money" else "legacy fixture value"
            category = "data"
        yield dict(id=case_id, family=family,route=route,public_route=route, reference=ref,
                   expected=ref["expected"], requirement=requirement,setup=setup,broken=broken,
                   diagnosis=dict(category=category,locator_type="css"))
