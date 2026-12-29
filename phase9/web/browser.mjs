import {chromium} from 'playwright-core'
import assert from 'node:assert/strict'
const browser=await chromium.launch({channel:'chrome',headless:true})
try {
 const page=await browser.newPage({viewport:{width:1360,height:1050}})
 page.setDefaultTimeout(120000)
 const base=process.env.PIGT_URL||'http://127.0.0.1:8099'
 const errors=[]
 let injecting=false
 page.on('pageerror',e=>errors.push(e.message))
 page.on('console',m=>{if(m.type()==='error'&&!injecting)errors.push(m.text())})
 page.on('requestfailed',r=>{if(!injecting)errors.push(r.url()+' '+r.failure()?.errorText)})
 page.on('response',r=>{if(r.status()>=400&&!injecting)errors.push(r.url())})
 const map=page.locator('canvas')
 const next=async action=>{
   const [response]=await Promise.all([page.waitForResponse(r=>r.url().includes('/forecast?')),action()])
   assert.ok(response.ok(),response.url())
   const result=await response.json()
   await map.waitFor()
   assert.equal(result.values.length,12225)
   assert.equal(await page.locator('aside small').first().textContent(),'VALID · '+result.valid+' UTC')
   return result
 }
 const change=async (key,value)=>{
   console.log(key,value)
   const result=await next(()=>page.locator('label').filter({hasText:new RegExp('^'+key.split(' ')[0])}).locator('select').selectOption(value))
   assert.equal(String(result[key==='Fold'?'fold':key==='Lead (days)'?'lead':key]),value)
   return result
 }
 await next(()=>page.goto(base))
 assert.equal(await map.evaluate(c=>c.getContext('2d').getImageData(0,0,605,605).data.filter((a,i)=>i%4===3&&a>0).length),12225*25)
 const node=page.locator('aside p').first()
 const old=await node.textContent()
 await map.hover({position:{x:250,y:250}})
 await page.waitForFunction(old=>document.querySelector('aside p').textContent!==old,old)
 await change('Fold','F2')
 await change('Fold','F3')
 await change('issue','2024-10-23')
 for(const m of ['stgcn','ridge','pigt_v3'])await change('model',m)
 for(const h of ['3','7','1','5'])await change('Lead (days)',h)
 const targets=await page.getByLabel('target').locator('option').allTextContents()
 assert.equal(targets.length,8)
 for(const t of targets)if(t!=='sst'&&t!=='swh')await change('target',t)
 const raw=await change('target','swh')
 await page.locator('summary').click()
 assert.ok((await page.locator('details').innerText()).includes('negative_swh '+raw.all_leads_raw.negative_swh))
 assert.ok((await page.locator('details').innerText()).includes(raw.checkpoint.sha256))
 if(process.env.PIGT_CAPTURE)await page.screenshot({path:'phase9/evidence/dashboard.png',fullPage:true})
 const adj=await change('view','adjusted')
 assert.ok(Math.min(...raw.values)<0)
 assert.deepEqual(adj.values,raw.values.map(x=>Math.max(0,x)))
 assert.deepEqual((await change('view','raw')).values,raw.values)
 assert.deepEqual(errors,[])
 injecting=true
 await page.route('**/forecast?*',async route=>{
   await page.getByRole('status').waitFor()
   await route.fulfill({status:503,body:'unavailable'})
 },{times:1})
 await page.getByLabel('model').selectOption('ridge')
 await page.getByRole('alert').waitFor()
 assert.equal(await map.count(),0)
 injecting=false
 await next(()=>page.getByRole('button',{name:'Retry'}).click())
 for(const bad of ['lead=2','issue=2026-01-01','target=bad','model=bad','fold=production']){
   const q=new URLSearchParams('fold=F1&issue=2023-12-31&lead=1&target=sst&model=ridge')
   q.set(...bad.split('='))
   assert.equal((await page.request.get(base+'/forecast?'+q)).status(),422)
 }
 assert.deepEqual(errors,[])
 await page.setViewportSize({width:390,height:844})
 await page.getByText('Experimental current data').click()
 await page.locator('article').waitFor()
 assert.equal(await map.count(),0)
 const status=await (await page.request.get(base+'/status')).json()
 await page.getByText(status.reason,{exact:false}).waitFor()
 assert.ok(['stale','unavailable'].includes(status.status))
 if(process.env.PIGT_CAPTURE)await page.screenshot({path:'phase9/evidence/availability.png',fullPage:true})
 assert.ok(await page.getByText('Operational · Unapproved').isDisabled())
 assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
 await page.getByText('Historical',{exact:true}).click()
 await map.waitFor()
 console.log(browser.version(),targets,Math.min(...raw.values),raw.all_leads_raw,'PASS')
}finally{await browser.close()}
