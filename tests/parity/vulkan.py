"""Hardware-only Vulkan parity through the public DLL. Run from repository root."""
import argparse
import ctypes as c
import json
import math
from pathlib import Path

i,u,b,p=c.c_int,c.c_uint,c.c_uint64,c.c_void_p
class Config(c.Structure):
    _fields_=[("size",u),("abi",u),("path",c.c_char_p),("backend",i),("mode",i),
              ("precision",i),("device",i),("threads",i),("batch",i),("micro",i),("isa",i),("limit",b)]
class Image(c.Structure):
    _fields_=[("size",u),("width",i),("height",i),("stride",i),("fmt",i),("data",c.c_char_p),("bytes",b)]
class Device(c.Structure):
    _fields_=[("index",i),("name",c.c_char*256)]
class Item(c.Structure):
    _fields_=[("size",u),("index",u),("text",c.c_char_p),("bytes",b),("score",c.c_float),
              ("det",c.c_float),("flags",u),("n",u),("polygon",c.POINTER(c.c_float)),("quad",c.POINTER(c.c_float))]
class Timing(c.Structure):
    _fields_=[("size",u),("reserved",u),("times",c.c_double*7)]

def bind(name,*args,ret=i):
    fn=getattr(lib,"lwocr_"+name)
    fn.argtypes=args
    fn.restype=ret
    return fn

def check(rc):
    if rc:
        raise RuntimeError(rc,error().decode(errors="replace"))

def mixed_lines(ctx):
    # Exercise attention tails (40x112), the longest ladder step, and scratch reuse.
    batch=bind("recognize_batch",p,p,u,p)
    images=[]
    for w,h in [(64,64),(32,64),(180,90),(180,60),(160,40),(640,32),(5000,32)]:
        data=bytes([127])*w*h
        images.append(Image(c.sizeof(Image),w,h,w,3,data,len(data)))
    output=p()
    check(batch(ctx,(Image*len(images))(*images),len(images),c.byref(output)))
    try:
        if count(output)!=len(images):
            raise ValueError("wrong mixed shape count")
        for j in range(len(images)):
            item=Item(c.sizeof(Item))
            check(get(output,j,c.byref(item)))
            if item.index!=j or not 0<=item.score<=1:
                raise ValueError("invalid mixed shape item")
    finally:
        free(output)

def paired_lines(ctx,w,h,data):
    # Different content, same shape. Check both orders and an odd tail.
    batch=bind("recognize_batch",p,p,u,p)
    def read(inputs,padded=False):
        out=p()
        images=[]
        for x in inputs:
            if padded:
                bgr=bytearray(x)
                bgr[0::3],bgr[2::3]=x[2::3],x[0::3]
                x=b"".join(bgr[j:j+3*w]+b"xx" for j in range(0,len(x),3*w))
            images.append(Image(c.sizeof(Image),w,h,3*w+(2 if padded else 0),
                                1 if padded else 2,x,len(x)))
        check(batch(ctx,(Image*len(images))(*images),len(images),c.byref(out)))
        try:
            if count(out)!=len(images):
                raise ValueError("paired result count")
            rows=[]
            for j in range(len(images)):
                item=Item(c.sizeof(Item))
                check(get(out,j,c.byref(item)))
                if item.index!=j:
                    raise ValueError("paired result order")
                rows.append((item.text,item.score))
            return rows
        finally:
            free(out)
    def dispatches():
        device,total=Device(),c.c_uint64()
        check(info(ctx,c.byref(device),c.byref(total)))
        return total.value
    blank=bytes([255])*len(data)
    start=dispatches()
    a,b=read([data])[0],read([blank])[0]
    singles=dispatches()-start
    if a[0]==b[0]:
        raise ValueError("pair fixtures must have distinct text")
    for inputs,expected in (([data,blank,data],[a,b,a]),([blank,data],[b,a])):
        start=dispatches()
        got=read(inputs,padded=len(inputs)==2)
        # Small grids fit a pair in the default 32 MiB recognition workspace.
        # A fallback to two independent calls would also pass text parity.
        if len(inputs)==2 and w<=8*h and dispatches()-start>=singles:
            raise ValueError("expected fewer dispatches for a same-shape pair")
        for actual,ref in zip(got,expected,strict=True):
            if actual[0]!=ref[0] or not abs(actual[1]-ref[1])<=1e-5:
                raise ValueError(("cross-line interference",actual,ref))

def resize_contract(ctx,w,h,data):
    # One grayscale page fits in staging, its RGB equivalent exceeds 32 MiB.
    # Compare GPU downsampling and the CPU input fallback on the same pixels.
    def detect(width,height,stride,fmt,pixels):
        img=Image(c.sizeof(Image),width,height,stride,fmt,pixels,len(pixels))
        r=p()
        check(infer(ctx,c.byref(img),c.byref(r)))
        try:
            rows=[]
            for j in range(count(r)):
                item=Item(c.sizeof(Item))
                check(get(r,j,c.byref(item)))
                rows.append((item.det,item.polygon[:28],item.quad[:8]))
            return rows
        finally:
            free(r)
    width,height=3501,3201
    gray=bytearray([255])*(width*height)
    for y in range(h):
        row=data[3*w*y:3*w*(y+1):3]
        row=bytes(v for v in row for _ in range(5))
        for dy in range(5):
            pos=(y*5+dy)*width
            gray[pos:pos+len(row)]=row
    rgb=bytearray(3*len(gray))
    rgb[0::3]=rgb[1::3]=rgb[2::3]=gray
    reference=detect(width,height,3*width,2,bytes(rgb))
    padded=b"".join(gray[i:i+width]+b"xyz" for i in range(0,len(gray),width))
    if not reference or reference!=detect(width,height,width+3,3,padded):
        raise ValueError("GPU grayscale resize differs from RGB fallback")

def run(mode,index):
    cfg=Config()
    check(init(c.byref(cfg),c.sizeof(cfg)))
    cfg.path=str(Path("models/OpenOCRv2").resolve()).encode()
    cfg.backend,cfg.device,cfg.mode=int(not args.cpu),index,mode
    cfg.threads=8 if args.cpu else 1
    ctx=p()
    if index==-1 and not args.cpu:
        cfg.device=99999
        if not create(c.byref(cfg),c.byref(ctx)) or ctx.value:
            raise RuntimeError("invalid adapter accepted")
        cfg.device=-1
        cfg.limit=1024
        if not create(c.byref(cfg),c.byref(ctx)) or ctx.value:
            raise RuntimeError("workspace limit ignored")
        cfg.limit=0
    check(create(c.byref(cfg),c.byref(ctx)))
    try:
        page=mode in (2,3,5)
        base=Path("build/ar" if mode>=4 else "build/page")
        gold=json.loads((base/"regions.json").read_bytes()) if page else None
        ppm=Path("build/page/page.ppm" if page else "build/line.ppm").read_bytes()
        magic,w,h,peak,data=ppm.split(maxsplit=4)
        w,h=int(w),int(h)
        if magic!=b"P6" or peak!=b"255" or len(data)!=3*w*h:
            raise ValueError("invalid fixture")
        if mode in (1,4) and not args.cpu:
            mixed_lines(ctx)
            paired_lines(ctx,w,h,data)
            # Nonuniform keys for a partial 32-token tile and the 1280-key limit.
            # Preserve the left edge of the text and pad long rows with white.
            for width in (3*h,20*h):
                rows=(data[y*3*w:y*3*w+3*min(w,width)] for y in range(h))
                line=b"".join(row.ljust(3*width,bytes([255])) for row in rows)
                paired_lines(ctx,width,h,line)
        if mode==2 and not args.cpu:
            resize_contract(ctx,w,h,data)
        before=Device()
        submissions=b()
        check(info(ctx,c.byref(before),c.byref(submissions)))
        prev=submissions.value
        first_page=None
        for step in range(args.repeat):
            if page and step%2:
                # Supply the same pixels as padded BGR rows to test both channel orders.
                pixels=bytearray(data)
                pixels[0::3],pixels[2::3]=data[2::3],data[0::3]
                padded=b"".join(pixels[j:j+3*w]+b"xx" for j in range(0,len(pixels),3*w))
                img=Image(c.sizeof(Image),w,h,3*w+2,1,padded,len(padded))
            else:
                img=Image(c.sizeof(Image),w,h,3*w,2,data,len(data))
            r=p()
            check(infer(ctx,c.byref(img),c.byref(r)))
            try:
                d=Device()
                total=b()
                check(info(ctx,c.byref(d),c.byref(total)))
                if args.cpu:
                    if total.value or d.index!=-1:
                        raise ValueError("CPU backend expected")
                elif total.value<=prev or d.index<0 or (index>=0 and d.index!=index):
                    raise ValueError("inactive or wrong device")
                prev=total.value
                tm=Timing(c.sizeof(Timing))
                check(timing(r,c.byref(tm)))
                n=count(r)
                print(d.name.decode(),mode,"dispatches",total.value,"items",n,"ms",*[round(x,2) for x in tm.times],flush=True)
                if n!=(len(gold) if page else 1):
                    raise ValueError("unexpected count")
                worst=[0,0,0]
                page_rows=[]
                for j in range(n):
                    row=Item(c.sizeof(Item))
                    check(get(r,j,c.byref(row)))
                    if mode!=2:
                        expected=gold[j]["text"] if page else "纯臻营养护发素"
                        if row.text.decode()!=expected or not 0<=row.score<=1:
                            raise ValueError((j,expected,row.text.decode(),row.score))
                    if page:
                        ref=gold[j]
                        diffs=[abs(row.det-ref["det_score"]),abs(row.score-ref["rec_score"]) if mode!=2 else 0]
                        coords=[]
                        for key,num in (("polygon",28),("quad",8)):
                            values=ref[key] if key=="polygon" else sum(ref[key],[])
                            coords.extend(abs(x-y) for x,y in zip(getattr(row,key)[:num],values,strict=True))
                        if not all(math.isfinite(v) for v in coords):
                            raise ValueError("nonfinite geometry")
                        diffs.append(max(coords))
                        if any(not v<=lim for v,lim in zip(diffs,(.001,.01,.1))):
                            raise ValueError((j,diffs))
                        worst=list(map(max,worst,diffs))
                        page_rows.append((row.text,row.det,row.score,row.polygon[:28],row.quad[:8]))
                if page:
                    if first_page is None:
                        first_page=page_rows
                    elif page_rows!=first_page:
                        raise ValueError("page text, scores or geometry changed on repeated input")
                    print("max det/rec/geometry differences",worst)
            finally:
                free(r)
    finally:
        destroy(ctx)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--dll",default="build/win-x64/Release/lw_openocr.dll")
    parser.add_argument("--cpu",action="store_true")
    parser.add_argument("--index",type=int,default=-1)
    parser.add_argument("--modes",default="14235")
    parser.add_argument("--repeat",type=int,default=2)
    args=parser.parse_args()
    lib=c.CDLL(str(Path(args.dll).resolve()))
    error=bind("last_error",ret=c.c_char_p)
    init=bind("config_init",p,u)
    create=bind("create",p,p)
    destroy=bind("destroy",p,ret=None)
    info=bind("backend_info",p,p,p)
    infer=bind("run",p,p,p)
    timing=bind("result_timing",p,p)
    count=bind("result_count",p,ret=u)
    get=bind("result_get",p,u,p)
    free=bind("result_free",p,ret=None)
    if args.repeat<1 or not args.modes:
        parser.error("empty benchmark")
    for m in args.modes:
        run(int(m),args.index)
