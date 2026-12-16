using System.Buffers;
using System.Runtime.InteropServices;
using System.Text;
using System.Runtime.CompilerServices;
[assembly: InternalsVisibleTo("InteropSmoke")]

namespace lw.OpenOCR;

public enum PixelFormat { Bgr8=1, Rgb8=2, Gray8=3 }
public enum CpuIsa { Auto=0, Scalar=1, Avx2=2, Sse2=4 /* report only */ }
public enum OcrBackend { Cpu=0, Vulkan=1 }
public sealed record VulkanDevice(int Index,string Name);
public enum OcrMode { Line=1, Detect=2, Full=3, LineAr=4, FullAr=5 }
public readonly record struct OcrPoint(float X,float Y);
public sealed record OpenOcrOptions(string ModelDirectory, int LogicalBatch=32, int MicroBatch=8) {
    public CpuIsa RequestedIsa {get;init;}
    public OcrBackend Backend {get;init;}=OcrBackend.Cpu;
    public int DeviceIndex {get;init;}=-1;
    public ulong MaxWorkspaceBytes {get;init;}
    public int Threads {get;init;}=1; public OcrMode Mode {get;init;}=OcrMode.Line; }
public readonly record struct PixelBuffer(ReadOnlyMemory<byte> Data,int Width,int Height,int Stride,PixelFormat Format);
public sealed record OcrItem(uint SourceIndex,string Text,float RecScore) {
    public float? DetScore {get;init;}
    public OcrPoint[]? Polygon {get;init;}
    public OcrPoint[]? Quad {get;init;}
}
public sealed record OcrTiming(double PreprocessMs,double EncoderMs,double HeadMs,double DecodeMs,double TotalMs) {
    public double DetectionMs {get;init;}
    public double CropMs {get;init;}
}
public sealed record OcrResult(IReadOnlyList<OcrItem> Items,OcrTiming Timing);
public sealed class OpenOcrException(int code,string message) : Exception(message) {
    public int Code {get;} = code;
}

public sealed class OpenOcrEngine : IDisposable {
    readonly ContextHandle context;
    public OcrMode Mode {get;}
    public OcrBackend Backend {get;}
    public static unsafe IReadOnlyList<VulkanDevice> GetVulkanDevices() {
        Check(Native.lwocr_vulkan_devices(null,0,out var count));
        if(count==0)return [];
        var devices=new Native.Device[count];
        fixed(Native.Device* data=devices)
            Check(Native.lwocr_vulkan_devices(data,(uint)devices.Length,out count));
        return devices.Take((int)count).Select(d=>new VulkanDevice(d.Index,d.Label)).ToArray();
    }
    public (int Index,string Name,ulong Dispatches) GetBackendInfo() {
        if(context.IsClosed)throw new ObjectDisposedException(nameof(OpenOcrEngine));
        Check(Native.lwocr_backend_info(context,out var adapter,out var count));
        return (adapter.Index,adapter.Label,count);
    }
    // ABI v1 builds before the CPU policy query cannot report their active kernels.
    public CpuIsa? GetCpuIsa() {
        if(context.IsClosed)throw new ObjectDisposedException(nameof(OpenOcrEngine));
        if(Backend!=OcrBackend.Cpu)return null;
        try {
            Check(Native.lwocr_get_cpu_isa(context,out var actual));
            return (CpuIsa)actual;
        } catch(EntryPointNotFoundException) { return null; }
    }
    static readonly UTF8Encoding Utf8 = new(false,true);
    static void Check(int status) {
        if(status!=0) throw new OpenOcrException(status,
            Native.ReadUtf8(Native.lwocr_last_error()) ?? "Native OCR error");
    }

    public OpenOcrEngine(OpenOcrOptions options) {
        if(options==null)throw new ArgumentNullException(nameof(options));
        if(string.IsNullOrWhiteSpace(options.ModelDirectory))throw new ArgumentException("Missing model directory");
        if(options.ModelDirectory.Contains('\0')) throw new ArgumentException("NUL in path");
        if(Native.lwocr_get_abi_version()!=1) throw new BadImageFormatException("Unsupported OCR ABI");
        Check(Native.lwocr_config_init(out var cfg,(uint)Marshal.SizeOf<Native.Config>()));
        Mode=options.Mode;
        Backend=options.Backend;
        cfg.Backend=(int)Backend;
        cfg.Isa=(int)options.RequestedIsa;
        cfg.Device=options.DeviceIndex;
        cfg.Workspace=options.MaxWorkspaceBytes;
        cfg.Mode=(int)Mode;
        cfg.Threads=options.Threads;
        cfg.Batch=options.LogicalBatch;
        cfg.Micro=options.MicroBatch;
        var path=Utf8.GetBytes(Path.GetFullPath(options.ModelDirectory)+"\0");
        cfg.Directory=Marshal.AllocCoTaskMem(path.Length);
        try { Marshal.Copy(path,0,cfg.Directory,path.Length); Check(Native.lwocr_create(in cfg,out context)); }
        finally { Marshal.FreeCoTaskMem(cfg.Directory); }
    }

    public OcrResult Run(PixelBuffer buffer) => RecognizeBatch([buffer]);

    public unsafe OcrResult RecognizeBatch(IReadOnlyList<PixelBuffer> images) {
        if(context.IsClosed)throw new ObjectDisposedException(nameof(OpenOcrEngine));
        if(images==null)throw new ArgumentNullException(nameof(images));
        int n=images.Count;
        if(n<1 || n>4096) throw new ArgumentOutOfRangeException(nameof(images));
        var native=new Native.Image[n];
        var pins=new MemoryHandle[n];
        try {
            for(int i=0;i<n;++i) {
                var b=images[i];
                long row=(long)b.Width*(b.Format==PixelFormat.Gray8?1:3);
                if(!Enum.IsDefined(typeof(PixelFormat),b.Format) || b.Width<=0 || b.Height<=0 || b.Stride<row ||
                   (long)(b.Height-1)*b.Stride+row>b.Data.Length)
                    throw new ArgumentException($"Invalid image at index {i}");
                pins[i]=b.Data.Pin();
                native[i]=new Native.Image { Size=(uint)Marshal.SizeOf<Native.Image>(),
                    Width=b.Width,Height=b.Height,Stride=b.Stride,Format=(int)b.Format,
                    Data=(IntPtr)pins[i].Pointer,Length=(ulong)b.Data.Length };
            }
            int status=Native.lwocr_recognize_batch(context,native,(uint)n,out var result);
            using(result) {
                Check(status);
                uint count=Native.lwocr_result_count(result);
                bool page=Mode is not (OcrMode.Line or OcrMode.LineAr), read=Mode!=OcrMode.Detect;
                if(page ? count>2000 : count!=n) throw new InvalidDataException("Result count mismatch");
                var items=new OcrItem[count];
                for(uint i=0;i<count;++i) {
                    var item=new Native.Item { Size=(uint)Marshal.SizeOf<Native.Item>() };
                    Check(Native.lwocr_result_get(result,i,ref item));
                    if(item.Index!=(page?0u:i) || item.Flags!=((read?3u:0u)|(page?12u:0u)) ||
                       (read && item.Text==IntPtr.Zero) ||
                       (page && (item.Count!=14 || item.Polygon==IntPtr.Zero || item.Quad==IntPtr.Zero)))
                        throw new InvalidDataException("Unexpected OCR item");
                    var text=read?Utf8.GetString((byte*)item.Text,checked((int)item.Bytes)):"";
                    items[i]=new(item.Index,text,item.Score) {
                        DetScore=page?item.Detection:null,
                        Polygon=page?new ReadOnlySpan<OcrPoint>((void*)item.Polygon,14).ToArray():null,
                        Quad=page?new ReadOnlySpan<OcrPoint>((void*)item.Quad,4).ToArray():null
                    };
                }
                var t=new Native.Timing { Size=(uint)Marshal.SizeOf<Native.Timing>() };
                Check(Native.lwocr_result_timing(result,ref t));
                return new(items,new(t.Preprocess,t.Encoder,t.Head,t.Decode,t.Total){DetectionMs=t.Detection,CropMs=t.Crop});
            }
        } finally {
            for(int i=0;i<n;++i) pins[i].Dispose();
        }
    }
    public void Dispose() => context.Dispose();
}
