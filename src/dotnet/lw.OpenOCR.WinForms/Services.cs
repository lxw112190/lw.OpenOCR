using System.Text.Json;
namespace lw.OpenOCR.WinForms;

// Called from the form's serialized job queue. Swap only after loading succeeds.
sealed class EngineService : IDisposable {
    OpenOcrEngine? active;
    public (int Index,string Name,ulong Dispatches) Info=>active?.GetBackendInfo()??(-1,"CPU",0);
    public string CpuLabel=>active?.GetCpuIsa() is {} isa ? "CPU · "+isa.ToString().ToUpperInvariant() : "CPU · ISA 未知";
    public bool Ready => active!=null;
    public async Task<bool> LoadAsync(string path, Func<bool> cancelled,OcrMode mode,int threads,OcrBackend backend,int device) {
        var next=await Task.Run(()=>new OpenOcrEngine(new(path){Mode=mode,Threads=threads,Backend=backend,DeviceIndex=device}));
        if(cancelled()) { next.Dispose(); return false; }
        active?.Dispose();
        active=next;
        return true;
    }
    public Task<OcrResult> RunAsync(PixelBuffer pixels) {
        var current=active??throw new InvalidOperationException("请先加载模型");
        return Task.Run(()=>current.Run(pixels));
    }
    public void Unload() { active?.Dispose(); active=null; }
    public void Dispose()=>Unload();
}

static class SettingsService {
    static readonly string FileName=Path.Combine(Environment.GetFolderPath(
        Environment.SpecialFolder.LocalApplicationData),"lw.OpenOCR","settings.json");
    public static string Load(string fallback) => File.Exists(FileName)
        ? JsonSerializer.Deserialize<string>(File.ReadAllText(FileName))??fallback : fallback;
    public static void Save(string path) {
        Directory.CreateDirectory(Path.GetDirectoryName(FileName)!);
        string tmp=FileName+"."+Guid.NewGuid().ToString("N")+".tmp";
        File.WriteAllText(tmp,JsonSerializer.Serialize(path));
        if(File.Exists(FileName))File.Replace(tmp,FileName,null);
        else File.Move(tmp,FileName);
    }
}

static class ExportService {
    public static void Save(string path,bool json,string model,OcrResult result,OcrMode mode,(int Index,string Name,ulong Dispatches) info) {
        File.WriteAllText(path,json
            ? JsonSerializer.Serialize(new {mode=mode switch {OcrMode.Line=>"rec_ctc",OcrMode.Detect=>"det",OcrMode.LineAr=>"rec_ar",OcrMode.FullAr=>"full_ar",_=>"full_ctc"},backend=info.Index<0?"cpu":"vulkan",device=info.Name,device_index=info.Index,dispatches=info.Dispatches,model,result})
            : string.Join(Environment.NewLine,result.Items.Select(x=>x.Text)));
    }
}
