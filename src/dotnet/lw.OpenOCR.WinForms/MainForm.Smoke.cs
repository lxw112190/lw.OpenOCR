using System.Text.Json;
namespace lw.OpenOCR.WinForms;

sealed partial class MainForm {
    void CheckCpuOptions() {
        if(Mode!=OcrMode.Full || OnGpu || !threads.Enabled || !threads.Visible || threads.Items.Count!=8 ||
           run.Enabled || copyText.Enabled || saveText.Enabled || saveJson.Enabled || release.Enabled || stop.Enabled)
            throw new Exception("Unexpected startup state");
        foreach(var size in new[]{Size,MinimumSize}) {
            Size=size;
            PerformLayout();
            foreach(Control c in threads.Parent!.Controls)
                if(c.Visible && (!threads.Parent.ClientRectangle.Contains(c.Bounds) ||
                    c is ComboBox && (c.Top!=threads.Top || c.Height!=threads.Height || c.Text.Length==0)))
                    throw new Exception("Selector clipped "+c.Text+" "+c.Bounds+" within "+c.Parent!.ClientRectangle);
        }
        threads.DroppedDown=true;
        if(!threads.DroppedDown)throw new Exception("CPU selector did not open");
        threads.DroppedDown=false;
        for(int i=0;i<8;i++) {
            threads.SelectedIndex=i;
            if(WorkerCount!=i+1 || !threads.Enabled)throw new Exception("CPU selector failed");
        }
        modes.SelectedIndex=0;
        threads.SelectedIndex=2;
        if(!threads.Enabled || WorkerCount!=3 || !scope.Visible)throw new Exception("Line thread limit");
        modes.SelectedIndex=1;
        if(WorkerCount!=3 || decoder.Visible || run.Text!="开始检测" || !threads.Enabled || busy)
            throw new Exception("Detection settings");
        modes.SelectedIndex=2;
        if(WorkerCount!=3 || !decoder.Visible || !threads.Enabled || busy)
            throw new Exception("CPU preference lost");
    }
    void CaptureForm(string target) {
        using var form=new Bitmap(Width,Height);
        DrawToBitmap(form,new Rectangle(Point.Empty,Size));
        form.Save(target,System.Drawing.Imaging.ImageFormat.Png);
    }
    internal async Task SampleSmoke(string model) {
        smoke=true;
        modelDirectory="";
        Environment.ExitCode=1;
        try {
            CheckCpuOptions();
            modes.SelectedIndex=0;
            await LoadModel(model);
            if(!engine.Ready) throw new Exception(state.Text);
            Size=MinimumSize;
            PerformLayout();
            var sample=actions.Controls.OfType<Button>().Single(b=>b.Text=="单行样例");
            sample.PerformClick();
            if(viewer.Photo==null || !run.Enabled) throw new Exception("Sample unavailable");
            using(var copy=new Bitmap(viewer.Photo)) {
                SetImage(null);
                PasteImage(copy);
            }
            viewer.Center(false);
            viewer.Center(true);
            await Execute();
            if(result==null || text.Text!=ImageLoader.SampleText)
                throw new Exception($"Sample failed {text.Text} {state.Text}");
            threads.SelectedIndex=5;
            if(engine.Ready || result!=null || WorkerCount!=6)
                throw new Exception("Stale line context after thread change");
            await LoadModel(model);
            await Execute();
            if(!engine.Ready || result==null || text.Text!=ImageLoader.SampleText || !saveText.Enabled || !saveJson.Enabled)
                throw new Exception("Line recognition failed after thread change");
            if(actions.Controls.Cast<Control>().Any(c=>Math.Abs(c.Top+c.Height/2-stop.Top-stop.Height/2)>1))
                throw new Exception("Toolbar misaligned "+actions.Width+" "+string.Join(" ",actions.Controls.Cast<Control>().Select(c=>c.Bounds)));
            foreach(Control button in actions.Controls)
                if(!actions.ClientRectangle.Contains(button.Bounds))
                    throw new Exception("Button clipped "+button.Text);
            foreach(Control button in files.Controls)
                if(!files.ClientRectangle.Contains(button.Bounds))
                    throw new Exception("Footer clipped "+button.Text+" "+button.Bounds+" within "+files.ClientRectangle);
            if(state.Width<250)throw new Exception("Status clipped "+state.Width);
            if(viewer.Width<100 || viewer.Height<80) throw new Exception($"Preview too small {viewer.Size}");
            Console.Error.WriteLine($"Sample OK {text.Text} {result.Items[0].RecScore} DPI={DeviceDpi} preview={viewer.Size}");
            actions.Controls.OfType<Button>().Single(b=>b.Text=="释放").PerformClick();
            if(engine.Ready || !run.Enabled || result!=null) throw new Exception("Unload failed");
            Environment.ExitCode=0;
        } catch(Exception e) { Console.Error.WriteLine(e); }
        finally { Close(); }
    }
    // Verify actual rendered pixels, including after resizing and switching away from 100%.
    void CheckPreview() {
        var original=Size;
        foreach(var (w,h,dpi) in new[]{(1440,540,300),(540,1440,72),(1440,1440,96)}) {
            using var image=new Bitmap(w,h);
            image.SetResolution(dpi,dpi);
            using(var g=Graphics.FromImage(image)){
                g.Clear(Color.White);
                foreach(int x in new[]{0,w-w/5})foreach(int y in new[]{0,h-h/5})
                    g.FillRectangle(Brushes.DarkBlue,x,y,w/5,h/5);
            }
            SetImage(ImageLoader.ConvertImage(image));
            viewer.Center(false);
            viewer.Center(true);
            foreach(var size in new[]{MinimumSize,original}){
                Size=size;
                PerformLayout();
                if(!ClientRectangle.Contains(RectangleToClient(viewer.RectangleToScreen(viewer.ClientRectangle))))
                    throw new Exception("Preview panel clipped");
                using var rendered=new Bitmap(viewer.Width,viewer.Height);
                viewer.DrawToBitmap(rendered,viewer.ClientRectangle);
                float scale=Math.Min((viewer.Width-24f)/w,(viewer.Height-24f)/h);
                foreach(int i in new[]{-1,1})foreach(int j in new[]{-1,1}){
                    int x=(int)(viewer.Width/2f+i*scale*w*.47f);
                    int y=(int)(viewer.Height/2f+j*scale*h*.47f);
                    var pixel=rendered.GetPixel(x,y);
                    if(pixel.R>30 || pixel.B<100)throw new Exception($"Preview corner missing {w}x{h} {dpi} dpi {size} {pixel}");
                }
            }
        }
        SetImage(null);
    }

    internal async Task PageSmoke(string model,string file,string output,bool ar,bool gpu) {
        smoke=true;
        modelDirectory="";
        modes.SelectedIndex=0;
        Environment.ExitCode=1;
        try {
            modelDirectory=model;
            modes.SelectedIndex=2;
            CaptureForm(output+".start.png");
            modes.SelectedIndex=0;
            modelDirectory="";
            CheckPreview();
            if(gpu){DiscoverDevices();backend.SelectedIndex=1;}
            if(ar){
                decoder.SelectedIndex=1;
                modelDirectory=model;
                SetImage(ImageLoader.Sample());
                run.PerformClick();
                await lastRun;
                if(result==null || text.Text!=ImageLoader.SampleText || Mode!=OcrMode.LineAr)
                    throw new Exception($"AR sample failed {text.Text} {state.Text}");
                decoder.SelectedIndex=0;
                if(engine.Ready || result!=null)throw new Exception("Decoder switch retained old engine");
                decoder.SelectedIndex=1;
                modelDirectory="";
            }
            modes.SelectedIndex=2;
            if(threads.Visible==gpu || threads.Enabled==gpu)throw new Exception("Wrong thread selector state");
            if(!gpu)threads.SelectedIndex=7;
            SetImage(ImageLoader.Load(file));
            modelDirectory=Path.Combine(model,"missing-model");
            run.PerformClick();
            await lastRun;
            if(!state.Text.Contains("缺少") || engine.Ready || !run.Enabled)throw new Exception("Missing model prompt");
            modelDirectory=model;
            run.PerformClick();
            await lastRun;
            if(result==null || table.Rows.Count!=result.Items.Count || result.Items.Count==0)
                throw new Exception(state.Text);
            table.CurrentCell=table.Rows[table.Rows.Count-1].Cells[1];
            if(result.Items.Any(i=>i.Polygon?.Length!=14 || i.Quad?.Length!=4 || !i.DetScore.HasValue))
                throw new Exception("Page geometry missing");
            using var bmp=new Bitmap(viewer.Width,viewer.Height);
            viewer.DrawToBitmap(bmp,viewer.ClientRectangle);
            if(gpu){
                var active=engine.Info;
                if(active.Index<0 || active.Dispatches==0)throw new Exception("No GPU work");
                if(!OpenOcrEngine.GetVulkanDevices().Any(d=>d.Index==active.Index && d.Name==active.Name))
                    throw new Exception("Active GPU missing from device selector");
            }
            SaveResult(output,true);
            CaptureForm(output+".png");
            tabs.SelectedIndex=1;
            CaptureForm(output+".details.png");
            Console.Error.WriteLine($"Page OK {state.Text} {timing.Text}");
            if(gpu){
                backend.SelectedIndex=0;
                if(engine.Ready || result!=null || !threads.Enabled)throw new Exception("GPU switch retained engine");
            }
            if(!gpu && !ar){
                modes.SelectedIndex=1;
                if(!threads.Enabled || WorkerCount!=8 || engine.Ready || result!=null)throw new Exception("Switch to detection");
                threads.SelectedIndex=1;
                run.PerformClick();
                if(threads.Enabled || !stop.Enabled || run.Enabled)throw new Exception("Busy controls");
                await lastRun;
                if(result==null || table.Rows.Count==0 || copyText.Enabled || saveText.Enabled || !saveJson.Enabled ||
                   text.TextLength!=0 || !threads.Enabled || tabs.SelectedTab!=detailsTab || tabs.TabCount!=1 || !table.Columns[3].Visible ||
                   table.Columns[1].Visible || table.Columns[2].Visible || WorkerCount!=2)
                    throw new Exception("Detection output "+state.Text);
                CaptureForm(output+".det.png");
                Console.Error.WriteLine($"Detection OK {table.Rows.Count} regions");
                modes.SelectedIndex=2;
            }
            threads.SelectedIndex=2;
            if(engine.Ready || result!=null || WorkerCount!=3 || !run.Enabled)
                throw new Exception("Thread change did not invalidate the engine");
            Environment.ExitCode=0;
        } catch(Exception e){Console.Error.WriteLine(e);}
        finally{ Close(); }
    }
    bool smoke;
    internal async Task Smoke(string model,string file) {
        smoke=true;
        modelDirectory="";
        modes.SelectedIndex=0;
        Environment.ExitCode=1;
        try {
            await LoadModel(Path.Combine(model,"missing-model"));
            if(engine.Ready || busy) throw new Exception("Missing model accepted");
            await LoadModel(model);
            if(!engine.Ready) throw new Exception(state.Text);
            bool rejected=false;
            try { using var invalid=ImageLoader.Load(Application.ExecutablePath); }
            catch(InvalidDataException) { rejected=true; }
            if(!rejected) throw new Exception("Bad image accepted");
            var drop=new DataObject();
            drop.SetData(DataFormats.FileDrop,new[]{file});
            var drag=new DragEventArgs(drop,0,0,0,DragDropEffects.Copy,DragDropEffects.None);
            OnDragEnter(drag);
            if(drag.Effect!=DragDropEffects.Copy) throw new Exception("File drag rejected");
            OnDragDrop(drag);
            if(viewer.Photo==null || !run.Enabled) throw new Exception("Drop failed");
            var pending=Execute();
            stop.PerformClick();
            await pending;
            if(result!=null || busy || !run.Enabled) throw new Exception("Cancel failed");
            await Execute();
            if(result==null || text.Text!="纯臻营养护发素" || table.Rows.Count!=1) throw new Exception(state.Text);
            var folder=Directory.CreateDirectory(Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N")));
            try {
                string txt=Path.Combine(folder.FullName,"结果.txt"), report=Path.Combine(folder.FullName,"结果.json");
                SaveResult(txt,false);
                SaveResult(report,true);
                using var data=JsonDocument.Parse(File.ReadAllBytes(report));
                var item=data.RootElement.GetProperty("result").GetProperty("Items")[0];
                if(File.ReadAllText(txt)!=text.Text || item.GetProperty("Text").GetString()!=text.Text ||
                   item.GetProperty("RecScore").GetSingle()!=result.Items[0].RecScore)
                    throw new Exception("Export round trip failed");
            } finally { folder.Delete(true); }
            SetImage(null);
            if(result!=null || run.Enabled) throw new Exception("Clear failed");
            SetImage(ImageLoader.Load(file));
            var finalJob=Execute();
            Close();
            if(!closing || !busy || IsDisposed) throw new Exception("Close raced inference");
            await finalJob;
            if(result!=null || busy) throw new Exception("Close retained result");
            Environment.ExitCode=0;
        } catch(Exception e) { Console.Error.WriteLine(e); }
        finally { if(!closing) Close(); }
    }
}
