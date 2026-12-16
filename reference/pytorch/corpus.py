"""Local synthetic parity only. No font files or images for redistribution."""
from run import ROOT, verify, digest, torch, np, load_file, json, sys, Path, Image
from PIL import ImageFont, ImageDraw
from concurrent.futures import ThreadPoolExecutor
import subprocess
import time
import math

verify()
folder = ROOT / "models/OpenOCRv2"
script = folder / "modeling_openocrv2_rec_ctc.py"
if digest(script) != "46f60ad2ca0813c50cedc47466bf1d3f0e5aa27b16adf9f6c90b02e98e1af542":
    raise ValueError("review updated source")
import importlib.util
spec = importlib.util.spec_from_file_location("ctc", script)
ref = importlib.util.module_from_spec(spec)
sys.modules["ctc"] = ref
spec.loader.exec_module(ref)
folder /= "rec_ctc"
torch.set_num_threads(1)
torch.manual_seed(0)
cfg = ref.OpenOCRv2RecConfig.from_dict(json.loads((folder/"config.json").read_bytes()))
model = ref.OpenOCRv2RecCTCModel(cfg).eval()
model.load_state_dict(load_file(folder/"model.safetensors"), strict=True)
driver = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
out.mkdir(parents=True,exist_ok=False)
font = Path("C:/Windows/Fonts/msyh.ttc")
rng = np.random.default_rng(157)
crops = []
records = []
for i in range(1000):
    prefix = ["A","货号","OCR","批次","SN:","票据","ID","测试","X-","数量"][i%10]
    text = prefix + str(1000+i)
    f = ImageFont.truetype(str(font), 19+i%12)
    x,y,r,b = f.getbbox(text)
    img = Image.new("RGB",(r-x+8,b-y+8),(253,251,249))
    ImageDraw.Draw(img).text((4-x,4-y),text,font=f,fill=(15,17,23))
    a = np.array(img)[:,:,::-1].copy()
    if i%3 == 0:
        a = np.clip(a.astype(float)+rng.normal(0,6,a.shape),0,255).astype(np.uint8)
    path = out/f"{i}.raw"
    a.tofile(path)
    crops.append(a)
    records.append(dict(id=i,rendered=text,sha256=digest(path)))
with torch.inference_mode():
    expected = model.recognize(crops, batch_size=32, micro_batch_size=8)
for record, (text,score) in zip(records,expected,strict=True):
    if not math.isfinite(score):
        raise ValueError(record)
    record["reference"] = [text,score]
(out/"reference.json").write_text(json.dumps(records,ensure_ascii=False),encoding="utf8")

def check(start):
    rows = crops[start:start+25]
    data = "".join(f"{start+j}.raw {a.shape[1]} {a.shape[0]}\n" for j,a in enumerate(rows))
    lines = subprocess.check_output([driver,folder],cwd=out,input=data.encode()).splitlines()
    for rec,line in zip(records[start:start+25],lines,strict=True):
        rec["native"] = json.loads(line)
    (out/f"batch-{start}.json").write_text(json.dumps(records[start:start+25]),encoding="utf8")
    return start

start_time = time.perf_counter()
with ThreadPoolExecutor(4) as pool:
    for i in pool.map(check,range(0,1000,25)):
        if (i+25)%100 == 0:
            block=records[:i+25]
            count=sum(r["native"][0]==r["reference"][0] for r in block)
            delta=max(abs(r["native"][1]-r["reference"][1]) for r in block)
            print(i+25,count,delta,time.perf_counter()-start_time,flush=True)
if count<999:
    raise SystemExit("text parity below 99.9%")
