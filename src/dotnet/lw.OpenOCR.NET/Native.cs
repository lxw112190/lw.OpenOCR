using System.Reflection;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace lw.OpenOCR;

internal sealed class ContextHandle : SafeHandleZeroOrMinusOneIsInvalid {
    public ContextHandle() : base(true) {}
    protected override bool ReleaseHandle() { Native.lwocr_destroy(handle); return true; }
}
internal sealed class ResultHandle : SafeHandleZeroOrMinusOneIsInvalid {
    public ResultHandle() : base(true) {}
    protected override bool ReleaseHandle() { Native.lwocr_result_free(handle); return true; }
}

internal static class Native {
    const string Lib = "lw_openocr";
    const CallingConvention C = CallingConvention.Cdecl;
    static Native() {
#if NET48
        if(IntPtr.Size!=8)throw new PlatformNotSupportedException("Requires x64");
    }
#else
        if (RuntimeInformation.ProcessArchitecture != Architecture.X64)
            throw new PlatformNotSupportedException("lw.OpenOCR requires x64");
        NativeLibrary.SetDllImportResolver(typeof(Native).Assembly, Resolve);
    }
    static IntPtr Resolve(string name, Assembly assembly, DllImportSearchPath? flags) =>
        name == Lib ? NativeLibrary.Load(Path.Combine(AppContext.BaseDirectory,"lw_openocr.dll")) : IntPtr.Zero;
#endif
    internal static unsafe string? ReadUtf8(IntPtr p) {
        if(p==IntPtr.Zero)return null;
        int n=0;
        while(((byte*)p)[n]!=0)n++;
        return System.Text.Encoding.UTF8.GetString((byte*)p,n);
    }

    [StructLayout(LayoutKind.Sequential)]
    internal unsafe struct Device {
        public int Index;
        public fixed byte Name[256];
        public string Label {get { fixed(byte* s=Name)return ReadUtf8((IntPtr)s)??""; }}
    }
    [DllImport(Lib,CallingConvention=C)]
    internal static extern unsafe int lwocr_vulkan_devices(Device* devices,uint capacity,out uint count);
    [DllImport(Lib,CallingConvention=C)]
    internal static extern int lwocr_backend_info(ContextHandle ctx,out Device device,out ulong dispatches);

    [StructLayout(LayoutKind.Sequential)]
    internal struct Config {
        public uint Size, Version;
        public IntPtr Directory;
        public int Backend, Mode, Precision, Device, Threads, Batch, Micro, Isa;
        public ulong Workspace;
    }
    [StructLayout(LayoutKind.Sequential)]
    internal struct Image {
        public uint Size;
        public int Width, Height, Stride, Format;
        public IntPtr Data;
        public ulong Length;
    }
    [StructLayout(LayoutKind.Sequential)]
    internal struct Item {
        public uint Size, Index;
        public IntPtr Text;
        public ulong Bytes;
        public float Score, Detection;
        public uint Flags, Count;
        public IntPtr Polygon, Quad;
    }
    [StructLayout(LayoutKind.Sequential)]
    internal struct Timing {
        public uint Size, Reserved;
        public double Preprocess, Detection, Crop, Encoder, Head, Decode, Total;
    }
    [DllImport(Lib,CallingConvention=C)] internal static extern int lwocr_get_cpu_isa(ContextHandle ctx,out int actual);
    [DllImport(Lib,CallingConvention=C)] internal static extern uint lwocr_get_abi_version();
    [DllImport(Lib,CallingConvention=C)] internal static extern int lwocr_config_init(out Config c,uint size);
    [DllImport(Lib,CallingConvention=C)] internal static extern int lwocr_create(in Config c,out ContextHandle ctx);
    [DllImport(Lib,CallingConvention=C)] internal static extern void lwocr_destroy(IntPtr ctx);
    [DllImport(Lib,CallingConvention=C)] internal static extern int lwocr_recognize_batch(ContextHandle ctx,[In] Image[] images,uint n,out ResultHandle result);
    [DllImport(Lib,CallingConvention=C)] internal static extern uint lwocr_result_count(ResultHandle r);
    [DllImport(Lib,CallingConvention=C)] internal static extern int lwocr_result_get(ResultHandle r,uint i,ref Item item);
    [DllImport(Lib,CallingConvention=C)] internal static extern int lwocr_result_timing(ResultHandle r,ref Timing t);
    [DllImport(Lib,CallingConvention=C)] internal static extern void lwocr_result_free(IntPtr r);
    [DllImport(Lib,CallingConvention=C)] internal static extern IntPtr lwocr_last_error();
}
