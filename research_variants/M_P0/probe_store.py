from common_m import *
from g_fixtures import local_page,launch,navigate,sync_playwright
with sync_playwright() as p:
    b=launch(p)
    pg=local_page(b)
    def look(scope):
        print(pg.locator(scope).first.evaluate("""r=>[...r.querySelectorAll('a,button,h1,h2,h3,p,span,input,dt,dd')].filter(e=>e.getClientRects().length).map(e=>[e.tagName,e.className.slice(0,36),e.getAttribute('aria-label')||e.innerText.slice(0,32),e.getAttribute('href')?.includes('/products/')?e.getAttribute('href'):'',e.parentElement.className.slice(0,20)].join('|')).slice(0,44).join('\\n')"""))
    navigate(pg,'/products?q=Purifier')
    look('main')
    navigate(pg,'/products/air-purifier-pro')
    look('main')
    pg.get_by_role('button',name='Add to Cart',exact=True).first.click(timeout=18000)
    pg.get_by_role('dialog').get_by_role('link',name='Checkout',exact=True).wait_for(timeout=18000)
    look('[role=dialog]')
    navigate(pg,'/cart')
    pg.locator('main h3').first.wait_for()
    look('main')
    b.close()
