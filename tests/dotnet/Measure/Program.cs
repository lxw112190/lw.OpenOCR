using lw.OpenOCR;
using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;

if(args.Length!=4 || args[0] is not ("stress" or "bench"))
    throw new ArgumentException("stress|bench MODEL LINE.ppm OUTPUT.json");
var stress=args[0]=="stress";
var sample=File.ReadAllBytes(args[2]);
var pixels=sample.AsMemory(sample.Length-290*45*3);
var line=new PixelBuffer(pixels,290,45,870,PixelFormat.Rgb8);
PixelBuffer[] shapes=[line,new(pixels,33,36,870,PixelFormat.Rgb8),new(pixels,17,29,870,PixelFormat.Gray8)];
using var process=Process.GetCurrentProcess();
object Memory(){
    process.Refresh();
    return new {ws=process.WorkingSet64,peak=process.PeakWorkingSet64,privateBytes=process.PrivateMemorySize64};
}
var before=Memory();
var clock=Stopwatch.StartNew();
using var engine=new OpenOcrEngine(new(args[1],1,1));
var load=clock.Elapsed.TotalMilliseconds;
var loaded=Memory();
var expected=new Dictionary<int,OcrItem>();
var rows=new List<(double wall,OcrTiming timing)>();
var snapshots=new List<object>();
int count=stress?1000:30;
for(int i=-5;i<count;i++){
    int shape=stress?(i+6)%3:0;
    clock.Restart();
    var result=engine.Run(shapes[shape]);
    double wall=clock.Elapsed.TotalMilliseconds;
    var item=result.Items.Single();
    if(!float.IsFinite(item.RecScore) || (shape==0 && item.Text!="纯臻营养护发素") ||
       (expected.TryGetValue(shape,out var prev) && prev!=item)) throw new Exception($"unstable output {i}");
    expected[shape]=item;
    if(i>=0) rows.Add((wall,result.Timing));
    if(i==-1 || (i+1)%50==0 || i==count-1){
        snapshots.Add(new {iteration=i+1,memory=Memory()});
        Console.WriteLine($"{DateTimeOffset.Now:O} completed {i+1}");
    }
}
object Stats(IEnumerable<double> values){
    var a=values.Order().ToArray();
    return new {mean=a.Average(),median=(a[(count-1)/2]+a[count/2])/2,p95=a[(int)Math.Ceiling(.95*count)-1]};
}
var report=new {schema=1,mode=args[0],cpu=Environment.GetEnvironmentVariable("PROCESSOR_IDENTIFIER"),
    os=Environment.OSVersion.ToString(),runtime=Environment.Version.ToString(),backend="cpu-auto-fp32",actualIsa=engine.GetCpuIsa()?.ToString(),
    dllSha256=Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory,"lw_openocr.dll")))),
    sampleSha256=Convert.ToHexString(SHA256.HashData(sample)),warmup=5,count,threads=1,logicalBatch=1,microBatch=1,
    before,loaded,model_load_ms=load,snapshots,expected,wall_ms=Stats(rows.Select(r=>r.wall)),
    native_total_ms=Stats(rows.Select(r=>r.timing.TotalMs)),encoder_ms=Stats(rows.Select(r=>r.timing.EncoderMs)),
    raw=rows.Select(r=>new {wall_ms=r.wall,native=r.timing})};
File.WriteAllText(args[3],JsonSerializer.Serialize(report,new JsonSerializerOptions{WriteIndented=true}));
