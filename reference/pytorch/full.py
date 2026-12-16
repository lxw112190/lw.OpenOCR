"""Pinned upstream full-page CPU reference; never imported by native binaries."""
import sys, json, hashlib, importlib.util
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file

root=Path(__file__).resolve().parents[2]
folder=root/'models/OpenOCRv2'
torch.set_num_threads(4)
def model(kind, prefix):
    name='modeling_openocrv2_'+kind
    lock=json.loads((root/{'det':'det-lock.json','rec_ctc':'model-lock.json','rec_ar':'ar-lock.json'}[kind]).read_bytes())
    for path, meta in lock["files"].items():
        if hashlib.sha256((folder/path).read_bytes()).hexdigest()!=meta["sha256"]:
            raise ValueError(path)
    spec=importlib.util.spec_from_file_location(name,folder/(name+'.py'))
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    config=getattr(mod,prefix.removesuffix('CTC').removesuffix('AR')+'Config').from_dict(json.loads((folder/kind/'config.json').read_bytes()))
    net=getattr(mod,prefix+'Model')(config).eval()
    net.load_state_dict(load_file(folder/kind/'model.safetensors'),strict=True)
    return mod, net

ar='--ar' in sys.argv
d, det=model('det','OpenOCRv2Det')
mod, rec=model('rec_ar','OpenOCRv2RecAR') if ar else model('rec_ctc','OpenOCRv2RecCTC')
out=Path(sys.argv[2])
out.mkdir(parents=True,exist_ok=True)
im=Image.open(sys.argv[1]).convert("RGB")
im.save(out/'page.ppm')
if ar:
    # Preserve the official greedy tokens including EOS for step-by-step checks.
    crop=np.array(Image.open(sys.argv[3]).convert("RGB"))[:,:,::-1].copy()
    Image.fromarray(crop[:,:,::-1]).save(out/'line.ppm')
    with torch.inference_mode():
        _,batch=next(mod.recognition_batches([crop],rec.config.preprocess_config))
        ids,probs=rec(pixel_values=torch.from_numpy(batch),return_token_scores=True)
        text,score=rec.recognize([crop])[0]
        line=dict(text=text,score=score,ids=ids[0].tolist(),probs=probs[0].tolist())
        print(line,flush=True)
        (out/'line.json').write_text(json.dumps(line,ensure_ascii=False,indent=2),encoding='utf8')
def hook(m,x,y):
    for k,v in y.items():
        v.contiguous().cpu().numpy().tofile(out/(k+'.bin'))
det.model.register_forward_hook(hook)
with torch.inference_mode():
    rows=det.ocr(im,rec)['regions']
for i,r in enumerate(rows):
    for k in ('quad','polygon'):
        r[k]=r[k].tolist()
    if not np.isfinite(r['rec_score']): raise ValueError(i)
    print(i,r['text'],flush=True)
(out/'regions.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
