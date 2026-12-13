// Test the installed Webia parser and file grouping independently of llama.cpp.
import {open, readdir} from 'node:fs/promises'
import {resolve,join} from 'node:path'
import {pathToFileURL} from 'node:url'
import assert from 'node:assert/strict'
const lib=resolve(process.argv[2] || join(process.env.HOME,'Downloads/WEBIA/webia/lib'))
const {HEADER_BYTES,describeGguf,readGgufMetadata}=await import(pathToFileURL(join(lib,'gguf.js')))
const {groupGguf}=await import(pathToFileURL(join(lib,'links.js')))
for(const dir of process.argv.slice(3)){
  const files=[]
  for(const path of (await readdir(dir)).filter(n=>n.endsWith('.gguf'))){
    const handle=await open(join(dir,path))
    const {size}=await handle.stat()
    const {buffer}=await handle.read(Buffer.alloc(HEADER_BYTES))
    await handle.close()
    const meta=readGgufMetadata(buffer)
    const info=describeGguf(meta)
    assert.equal(info.kind,path==='mmproj.gguf'?'projector':'model')
    assert.equal(info.audio,false)
    files.push({path,size})
    console.log(path,meta['general.architecture'],info.kind)
  }
  const {choices,projectors}=groupGguf(files)
  assert.deepEqual(choices.map(c=>c.quant).sort(),['Q5_K_M','Q8_0'])
  assert.equal(projectors.length,1)
}
