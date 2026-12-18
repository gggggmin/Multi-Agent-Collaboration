from common_m import *
from g_fixtures import local_page,launch,navigate,sync_playwright,CATEGORIES
from concurrent.futures import ThreadPoolExecutor
def inspect(worker):
    with sync_playwright() as p:
        b=launch(p)
        for cat in CATEGORIES[worker::3]:
            pg=local_page(b)
            try:
                navigate(pg,"/c/"+cat)
                cards=pg.locator('main a[href*="/products/"]:has(h3)')
                cards.first.wait_for()
                data=cards.evaluate_all("""els=>els.map(e=>({
                 name:e.querySelector('h3').innerText,
                 slug:new URL(e.href).pathname.split('/').pop(),
                 price:[...e.querySelectorAll('span')].filter(s=>/^[$]/.test(s.innerText)).at(-1)?.innerText
                }))""")
                print(cat,len(data),flush=True)
                save(HERE/'catalog'/(cat.split('/')[-1]+'.json'),dict(category=cat,items=data))
            except Exception as exc: print(cat,type(exc).__name__)
            finally: pg.context.close()
        b.close()
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool: list(pool.map(inspect,range(3)))
