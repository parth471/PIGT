import React, {useEffect,useState,useRef} from "react"
import {createRoot} from "react-dom/client"

type Field = {target:string,issue:string,timeline:{history_start:string},lat_lon:number[][],nodes:number[],values:number[],unit:string,valid:string,
  status:string,device:string,checkpoint:{sha256:string},all_leads_raw:Record<string,number>}
async function get(url:string,signal:AbortSignal){
  const r=await fetch(url,{signal})
  if(!r.ok){await r.text();throw Error("Replay unavailable ("+r.status+")")}
  return r.json()
}
function MapView({data:d}:{data:Field}){
  const ref=useRef<HTMLCanvasElement>(null)
  const [index,pick]=useState(0)
  const cyclic=d.target==="wind_direction"
  const signed=d.target.endsWith("_current")
  const limit=Math.max(...d.values.map(Math.abs))
  const lo=cyclic?0:signed?-limit:Math.min(...d.values),hi=cyclic?360:signed?limit:Math.max(...d.values)
  function color(t:number){
    return cyclic?"hsl("+360*t+" 75% 57%)":signed?
      "hsl("+(t<.5?210:9)+" 77% "+(95-50*Math.abs(2*t-1))+"%)":
      "hsl("+(250-208*t)+" 78% "+(32+32*t)+"%)"
  }
  useEffect(()=>{
    const c=ref.current!.getContext("2d")!
    c.clearRect(0,0,605,605)
    d.lat_lon.forEach(([lat,lon],i)=>{
      c.fillStyle=color((d.values[i]-lo)/(hi-lo||1))
      c.fillRect(Math.round((lon-80)*60),Math.round((20-lat)*60),5,5)
    })
  },[d])
  const [lat,lon]=d.lat_lon[index]
  return <section><canvas aria-label="Bay of Bengal, north up" width="605" height="605" ref={ref}
    onPointerMove={event=>{
      const r=event.currentTarget.getBoundingClientRect()
      const x=80+((event.clientX-r.left)*605/r.width-2.5)/60
      const y=20-((event.clientY-r.top)*605/r.height-2.5)/60
      let best=Infinity
      let node=0
      d.lat_lon.forEach(([a,b],i)=>{const dist=(a-y)**2+(b-x)**2
        if(dist<best){best=dist;node=i}})
      pick(node)
    }}/>
    <aside><small>VALID · {d.valid} UTC</small>
      <b>{d.values[index].toFixed(3)} {d.unit}</b>
      <p>Nearest node {d.nodes[index]}<br/>{lat.toFixed(3)}° N · {lon.toFixed(3)}° E</p>
      <i style={{background:"linear-gradient(90deg,"+Array.from({length:21},(_,i)=>color(i/20)).join(",")+")"}}/><p>{lo.toFixed(2)} – {hi.toFixed(2)} {d.unit}</p>
      <p>North ↑ · 10–20° N · 80–90° E<br/>Blank cells are outside graph support.</p>
      <p>History {d.timeline.history_start} to {d.issue}<br/>CMEMS ocean · ERA5 air<br/>Historical · No remaining lead</p>
      <small>{d.device} · Preview policy {d.status}</small>
      <details><summary>Raw flags across four leads</summary>
        {Object.entries(d.all_leads_raw).map(([k,v])=><p key={k}>{k} {v}</p>)}
        <p>SHA-256 {d.checkpoint.sha256}</p></details>
    </aside></section>
}
function App(){
  const [mode,changeMode]=useState("Historical")
  const [source,setSource]=useState<{status:string,age_hours:number|null,reason:string,snapshot:{history_end?:string,history_start?:string,fields?:string[],result?:string}}>()
  useEffect(()=>{
    const c=new AbortController()
    get("/status",c.signal).then(setSource).catch(()=>setSource(undefined))
    return ()=>c.abort()
  },[mode])
  const [fold,setFold]=useState("F1")
  const [options,setOptions]=useState<{issues:string[],targets:string[],models:string[],history?:string}>({issues:[],targets:[],models:[]})
  const [params,set]=useState({issue:"",model:"pigt_v3",lead:"1",target:"sst",view:"raw"})
  const [data,show]=useState<Field>()
  const [error,fail]=useState("")
  const [retry,reload]=useState(0)
  useEffect(()=>{
    const c=new AbortController()
    get("/origins?fold="+fold,c.signal).then(o=>{
      setOptions(o);set(p=>({...p,issue:o.issues[0],model:o.models.includes(p.model)?p.model:o.models[0]}))
    }).catch(e=>{if(!c.signal.aborted)fail(e.message)})
    return ()=>c.abort()
  },[fold,retry])
  useEffect(()=>{
    const c=new AbortController()
    show(undefined);fail("")
    if(params.issue)get("/forecast?"+new URLSearchParams({fold,...params}),c.signal)
      .then(show).catch(e=>{if(!c.signal.aborted)fail(e.message)})
    return ()=>c.abort()
  },[params,fold])
  function select(label:string,value:string,list:string[],change:(s:string)=>void){
    return <label key={label}>{label}<select value={value} onChange={e=>change(e.target.value)}>
      {list.map(s=><option key={s}>{s}</option>)}</select></label>
  }
  return <><header>PIGT / OCEAN RESEARCH · NO LIVE DATA</header><h1>Bay of Bengal</h1>
    <div className="modes">{["Historical","Experimental current data"].map(m=>
      <button key={m} aria-pressed={mode===m} onClick={()=>changeMode(m)}>{m}</button>)}
      <button disabled>Operational · Unapproved</button></div>
    {mode!=="Historical"?<article><h2>Forecast {source?.status??"unavailable"}</h2>
      <p>{source?.reason??"Checking source evidence"}. No forecast issued.</p>
      <p>Latest acquisition test · {source?.snapshot.history_start} to {source?.snapshot.history_end} UTC<br/>
      {source?.snapshot.fields?.join(" · ")}<br/>{source?.snapshot.result}</p>
      <p>Age since last input day ended · {source?.age_hours?.toFixed(1)??"Unknown"} hours<br/>
      Publication time unverified · Effective lead unavailable</p></article>:<>
    <p>12,225 ocean nodes · {options.history==="demo"?"Compact demo · 6 origins":"Archived evaluation"} · Current data {source?.status??"unknown"}</p>
    <nav>{select("Fold",fold,["F1","F2","F3"],s=>{
      setFold(s);setOptions({issues:[],targets:[],models:[]});set({...params,issue:""})})}
    {Object.entries({issue:options.issues,model:options.models,lead:["1","3","5","7"],
      target:options.targets,view:["raw","adjusted"]}).map(([k,list])=>
        select(k==="lead"?"Lead (days)":k,params[k as keyof typeof params],list,s=>set({...params,[k]:s})))}</nav>
    {data?<MapView data={data}/>:error?<p role="alert">{error} <button onClick={()=>{
      fail("")
      if(params.issue)set({...params})
      else reload(retry+1)
    }}>Retry</button></p>:<p role="status">Loading historical fields…</p>}</>}</>
}
createRoot(document.getElementById("root")!).render(<App/>)
