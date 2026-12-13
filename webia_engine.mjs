// Run the installed Webia CPU engine without a browser or HTTP server.
// Node supplies browser worker messaging and local WASM file reads only.
import assert from 'node:assert/strict'
import {Worker} from 'node:worker_threads'
import {resolveObjectURL} from 'node:buffer'
import {readFile} from 'node:fs/promises'
import {resolve,join,dirname,basename} from 'node:path'
import {pathToFileURL} from 'node:url'
const [root,model,sample,expected]=process.argv.slice(2)
if(!expected) throw Error('Provide Webia root, decoder GGUF, image and expected text')
const webia=resolve(root)
globalThis.self=globalThis
globalThis.location=pathToFileURL(webia+'/index.html')
navigator.storage={getDirectory(){throw Error("No cache")}}
Object.defineProperty(navigator,'hardwareConcurrency',{value:2})
const base=`
globalThis.self=globalThis
globalThis.WorkerGlobalScope=true
globalThis.onmessage=null
globalThis.location=new URL("${location.href}")
globalThis.navigator ||= {userAgent:"Node"}
const {parentPort,workerData}=require("node:worker_threads")
globalThis.postMessage=(data,transfers)=>parentPort.postMessage(data,transfers)
globalThis.addEventListener=(event,listener)=>{if(event==='message')parentPort.on('message', data=>listener({data}))}
globalThis.close=()=>parentPort.close()
globalThis.XMLHttpRequest=class {
  open(method,url) {
    this.url=new URL(url)
    if(this.url.protocol!=='file:'||!this.url.pathname.endsWith('.wasm'))throw Error("Offline")
  }
  send() {
    const data=require('node:fs').readFileSync(this.url)
    this.response=data.buffer.slice(data.byteOffset,data.byteOffset+data.byteLength)
    this.status=200
    if(this.onload)this.onload()
  }
}
const realFetch=globalThis.fetch
globalThis.fetch=async (url,options)=>{
 if(String(url).startsWith("blob:"))return realFetch(url,options)
 const target=new URL(url)
 if(target.protocol!=="file:"||!target.pathname.endsWith(".wasm"))throw Error("Offline")
 return new Response(await require('node:fs/promises').readFile(target),{headers:{'Content-Type':'application/wasm'}})
}
workerData.text().then(async source=>{
 globalThis.process=undefined
 await import('data:text/javascript;base64,'+Buffer.from(source).toString('base64'))
 if(self.onmessage)parentPort.on('message', data=>self.onmessage({data}))
}).catch(e=>{console.error(e.message,String(e.stack).slice(0,200));parentPort.close()})
`
globalThis.Worker=class {
 constructor(url) {
  this.w=new Worker(base,{eval:true,workerData:resolveObjectURL(url)})

  this.w.on('error',e=>console.error(e.message,String(e.stack).slice(0,200)))
  this.w.on('message',data=>this.onmessage({data}))
 }
 postMessage(...args){this.w.postMessage(...args)}
 terminate(){this.w.terminate()}
}
const llm=await import(pathToFileURL(join(webia,'lib/engines/llm.js')))
const timeout=setTimeout(()=>{console.error('timeout');process.exit(2)},320000)
try{
const key=basename(model,'.gguf')
const blobs=await Promise.all([model,join(dirname(model),'mmproj.gguf')].map(async path=>
  new File([await readFile(path)],basename(path))))
const image=await readFile(sample)
const info=await llm.load({key,blobs,backend:'cpu',context:4096})
assert.equal(info.has_image_input,true)
const text=await llm.chat({messages:[{role:'user',image:image.buffer.slice(image.byteOffset,image.byteOffset+image.byteLength),content:'Extract the text in the image.'}],onText:()=>{},temperature:0,maxTokens:64})
console.log(JSON.stringify({key,backend:llm.loaded().backend,prediction:text}))
assert.equal(text.trim().replace(/\s+/g,' '),expected.trim().replace(/\s+/g,' '))
} catch(e){console.error(e.message,String(e.stack).slice(0,600));process.exitCode=1}
finally{await llm.unload();clearTimeout(timeout)}
