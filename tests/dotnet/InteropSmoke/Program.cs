using lw.OpenOCR;
using System.Runtime.InteropServices;

static void Expect(bool ok) { if(!ok) throw new Exception("Interop contract failed"); }
Expect(Marshal.SizeOf<Native.Config>()==56 && Marshal.SizeOf<Native.Image>()==40);
Expect(Marshal.SizeOf<Native.Item>()==56 && Marshal.SizeOf<Native.Timing>()==64);
Expect(Marshal.OffsetOf<Native.Image>("Data").ToInt32()==24);
Expect(Marshal.OffsetOf<Native.Item>("Polygon").ToInt32()==40);
try { using var missing = new OpenOcrEngine(new("不存在的目录")); throw new Exception(); }
catch(OpenOcrException e) when(e.Code==2) {}
if(args is ["--abi-only"]) return;
var bytes=File.ReadAllBytes(args[1]);
var image=new PixelBuffer(bytes.AsMemory(bytes.Length-290*45*3),290,45,870,PixelFormat.Rgb8);
using var engine=new OpenOcrEngine(new(args[0]));
if(engine.GetCpuIsa() is {} actual) {
    Expect(actual is CpuIsa.Avx2 or CpuIsa.Sse2 or CpuIsa.Scalar);
    using var scalar=new OpenOcrEngine(new(args[0]){RequestedIsa=CpuIsa.Scalar});
    Expect(scalar.GetCpuIsa()==CpuIsa.Scalar);
    Console.WriteLine($"CPU {actual}, explicit scalar OK");
}
try { engine.Run(image with {Stride=1}); throw new Exception(); }
catch(ArgumentException) {}
var result=engine.RecognizeBatch([image,new PixelBuffer(new byte[4],2,2,2,PixelFormat.Gray8)]);
using var gate=new Barrier(2);
Task<int> ConcurrentRun()=>Task.Factory.StartNew(()=>{
    if(!gate.SignalAndWait(TimeSpan.FromSeconds(15))) throw new TimeoutException();
    try { engine.Run(image); return 0; }
    catch(OpenOcrException e) { return e.Code; }
},TaskCreationOptions.LongRunning);
var statuses=await Task.WhenAll(ConcurrentRun(),ConcurrentRun());
Expect(statuses.Order().SequenceEqual(new[]{0,6}));
engine.Dispose();
Console.WriteLine(System.Text.Json.JsonSerializer.Serialize(result));
Expect(result.Items.Count==2 && result.Items[0].Text=="纯臻营养护发素");
Expect(Math.Abs(result.Items[0].RecScore-0.999926865)<1e-5 && result.Items[1].SourceIndex==1);
Expect(result.Timing.EncoderMs>0 && result.Timing.TotalMs>=result.Timing.EncoderMs);
try { engine.Run(image); throw new Exception(); }
catch(ObjectDisposedException) {}

if(args.Length>2 && args[2]=="--ar"){
    using var ar=new OpenOcrEngine(new(args[0]){Mode=OcrMode.LineAr,Threads=2});
    var lines=ar.RecognizeBatch([image,image]);
    Expect(lines.Items.Count==2);
    for(int i=0;i<2;i++){
        Expect(lines.Items[i].SourceIndex==i && lines.Items[i].Text=="纯臻营养护发素");
        Expect(Math.Abs(lines.Items[i].RecScore-.95231346)<.001);
    }
    Console.WriteLine("AR SDK batch passed");
}
