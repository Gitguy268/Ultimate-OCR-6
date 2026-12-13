"""Repack the 0.8B model for Wllama versions expecting separate Qwen3.5 tensors."""
from pathlib import Path
import sys
import hashlib

def separate(name,data):
    if name.endswith('.attn_qkv_gate.weight'):
        sizes,parts=(6144,2048),('attn_qkv','attn_gate')
    elif name.endswith('.ssm_beta_alpha.weight'):
        sizes,parts=(16,16),('ssm_beta','ssm_alpha')
    else:
        return [(name,data)]
    if data.ndim!=2 or len(data)!=sum(sizes):
        raise ValueError(f'Unexpected dimensions for {name}')
    prefix=name.rsplit('.',2)[0]
    return [(f'{prefix}.{part}.weight',rows) for part,rows in
            zip(parts,(data[:sizes[0]],data[sizes[0]:]))]

def convert(src,dst):
    import gguf
    if dst.exists():
        raise FileExistsError(dst)
    reader=gguf.GGUFReader(src)
    if reader.get_field('general.architecture').contents()!='qwen35':
        raise ValueError('Expected Qwen3.5')
    writer=gguf.GGUFWriter(dst,'qwen35',endianess=reader.endianess)
    for field in reader.fields.values():
        if field.name=='general.architecture' or field.name.startswith('GGUF.'):
            continue
        writer.add_key_value(field.name,field.contents(),field.types[0],
                             sub_type=field.types[-1] if len(field.types)>1 else None)
    expected={}
    for tensor in reader.tensors:
        for name,rows in separate(tensor.name,tensor.data):
            writer.add_tensor(name,rows,raw_dtype=tensor.tensor_type)
            expected[name]=(tensor.tensor_type,rows.shape,hashlib.sha256(rows).digest())
    if len(expected)!=len(reader.tensors)+36:
        raise ValueError('Expected both fused weights in each of 18 linear attention layers')
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    out=gguf.GGUFReader(dst)
    for tensor in out.tensors:
        if expected.pop(tensor.name)!=(tensor.tensor_type,tensor.data.shape,hashlib.sha256(tensor.data).digest()):
            raise ValueError(tensor.name)
    if expected:
        raise ValueError('Lost tensors during repack')
    print(dst,len(out.tensors),'tensor hashes verified',flush=True)

if __name__=='__main__':
    src,dst=map(Path,sys.argv[1:])
    convert(src,dst)
