using System.Diagnostics;
namespace lw.OpenOCR.WinForms;

sealed partial class MainForm : Form {
    readonly TabPage textTab=new("识别文本"){Padding=new Padding(10)};
    readonly TabPage detailsTab=new("明细");
    readonly TabControl tabs=new(){Dock=DockStyle.Fill};
    readonly ComboBox modes=new(){DropDownStyle=ComboBoxStyle.DropDownList,Width=150,AccessibleName="工作模式"};
    readonly ComboBox decoder=new(){DropDownStyle=ComboBoxStyle.DropDownList,Width=155,AccessibleName="识别方式"};
    readonly ComboBox backend=new(){DropDownStyle=ComboBoxStyle.DropDownList,Width=312,DropDownWidth=490,AccessibleName="推理设备"};
    IReadOnlyList<VulkanDevice> adapters=[];
    bool OnGpu=>backend.SelectedIndex>0;
    int DeviceIndex=>backend.SelectedIndex>1?adapters[backend.SelectedIndex-2].Index:-1;
    bool IsLine=>modes.SelectedIndex==0;
    bool UseAr=>decoder.SelectedIndex==1;
    OcrMode Mode=>modes.SelectedIndex switch {
        1=>OcrMode.Detect,
        2=>UseAr?OcrMode.FullAr:OcrMode.Full,
        _=>UseAr?OcrMode.LineAr:OcrMode.Line
    };
    readonly ComboBox threads=new(){DropDownStyle=ComboBoxStyle.DropDownList,Width=95,AccessibleName="CPU 线程上限"};
    readonly Label threadLabel=Caption("CPU 线程");
    readonly Label decodeLabel=Caption("解码");
    readonly ToolTip tips=new(){AutoPopDelay=12000};
    readonly Button release=new(){Text="释放"};
    readonly Button clear=new(){Text="清空"};
    readonly Button copyText=new(){Text="复制"};
    readonly Button saveText=new(){Text="导出 TXT"};
    readonly Button saveJson=new(){Text="导出 JSON"};
    readonly Label modelState=Caption("");
    readonly Label scope=Caption("");
    static Label Caption(string title)=>new(){Text=title,AutoSize=true,Anchor=AnchorStyles.Left,
        ForeColor=Color.FromArgb(54,78,104),UseMnemonic=false};
    int WorkerCount=>IsLine || OnGpu?1:threads.SelectedIndex+1;
    readonly ImageViewer viewer=new();
    readonly Label state=new(){Dock=DockStyle.Fill,AutoEllipsis=true,TextAlign=ContentAlignment.MiddleLeft,
        UseMnemonic=false,ForeColor=Color.FromArgb(25,68,108)};
    readonly Label timing=new(){AutoEllipsis=true,Dock=DockStyle.Fill,MinimumSize=new Size(0,38),Padding=new Padding(6),ForeColor=Color.DarkSlateGray};
    readonly Label modelPath=new(){UseMnemonic=false,ForeColor=Color.SlateGray,AutoEllipsis=true,Dock=DockStyle.Fill,TextAlign=ContentAlignment.MiddleLeft};
    readonly TextBox text=new(){Multiline=true,ScrollBars=ScrollBars.Vertical,ReadOnly=true,Dock=DockStyle.Fill,Font=new Font("Microsoft YaHei UI",12),BorderStyle=BorderStyle.None,BackColor=Color.White};
    readonly DataGridView table=new(){Dock=DockStyle.Fill,ReadOnly=true,AllowUserToAddRows=false,
        AutoSizeColumnsMode=DataGridViewAutoSizeColumnsMode.Fill,RowHeadersVisible=false,BackgroundColor=Color.White};
    readonly FlowLayoutPanel actions=new(){AutoSize=true,Dock=DockStyle.Fill};
    readonly FlowLayoutPanel files=new(){AutoSize=true,Dock=DockStyle.Fill};
    readonly Button stop=new(){Text="取消",AutoSize=true,Enabled=false};
    readonly Button run=new(){Text="开始识别",AutoSize=true,BackColor=Color.FromArgb(20,94,176),ForeColor=Color.White};
    string modelDirectory="";
    readonly EngineService engine=new();
    OcrResult? result;
    bool busy,cancel,closing;
    Task lastRun=Task.CompletedTask;
    string? MissingFile(string root) {
        if(!IsLine)
            foreach(var file in new[]{"det/config.json","det/model.safetensors"})
                if(!File.Exists(Path.Combine(root,file)))return file;
        if(Mode!=OcrMode.Detect)
        {
            string folder=UseAr?"rec_ar":"rec_ctc";
            foreach(var file in new[]{"config.json","model.safetensors","characters.json"})
                if(!File.Exists(Path.Combine(root,folder,file)))return folder+"/"+file;
        }
        return null;
    }
    bool DetectOnly=>Mode==OcrMode.Detect;
    string RequiredModels=>DetectOnly?"det":(IsLine?"":"det 和 ")+(UseAr?"rec_ar":"rec_ctc");
    string StartLabel=>DetectOnly?"开始检测":"开始识别";
    void ConfigurationChanged() {
        if(busy)return;
        engine.Unload();
        ClearOutput();
        tabs.SelectedTab=DetectOnly?detailsTab:textTab;
        state.Text=ImageHint();
    }
    string ImageHint() {
        if(viewer.Photo is not {} img)return "打开图片、粘贴或试用单行样例";
        string action=engine.Ready?StartLabel:MissingFile(modelDirectory)==null?$"点击“{StartLabel}”自动加载模型":"请选择模型目录";
        return $"{img.Width} × {img.Height} px   ·   {action}";
    }
    void RefreshControls() {
        bool hasImage=viewer.Photo!=null;
        bool hasText=!DetectOnly && !string.IsNullOrWhiteSpace(text.Text);
        backend.Enabled=modes.Enabled=!busy;
        threads.Visible=threadLabel.Visible=!OnGpu;
        threads.Enabled=!busy && !OnGpu;
        decoder.Visible=decodeLabel.Visible=!DetectOnly;
        decoder.Enabled=!busy && !DetectOnly;
        scope.Text=OnGpu?"GPU 推理不使用 CPU 线程设置":IsLine?"单行使用 1 线程，所选上限用于整图和检测":"";
        scope.Visible=scope.Text.Length>0;
        viewer.SingleLine=IsLine;
        foreach(Control c in actions.Controls)if(c!=stop)c.Enabled=!busy;
        stop.Enabled=busy && !cancel;
        release.Enabled=!busy && engine.Ready;
        clear.Enabled=files.Enabled=!busy && hasImage;
        copyText.Enabled=saveText.Enabled=!busy && hasText;
        saveJson.Enabled=!busy && result!=null;
        run.Enabled=!busy && hasImage;
        run.Text=busy?"处理中…":StartLabel;
        run.BackColor=run.Enabled?Color.FromArgb(20,94,176):Color.FromArgb(224,231,239);
        run.ForeColor=run.Enabled?Color.White:SystemColors.GrayText;
        run.FlatAppearance.BorderSize=0;
        modelState.Text=engine.Ready?"模型已加载":MissingFile(modelDirectory)==null?"模型就绪 · 按需加载":"请选择模型目录";
        modelState.ForeColor=engine.Ready?Color.SeaGreen:Color.SlateGray;
        if(DetectOnly && tabs.TabPages.Contains(textTab))tabs.TabPages.Remove(textTab);
        if(!DetectOnly && !tabs.TabPages.Contains(textTab))tabs.TabPages.Insert(0,textTab);
        detailsTab.Text=DetectOnly?"检测区域":"明细";
        table.Columns[1].Visible=table.Columns[2].Visible=!DetectOnly;
        table.Columns[3].Visible=!IsLine;
        string root=Path.GetFileName(modelDirectory.TrimEnd(Path.DirectorySeparatorChar,Path.AltDirectorySeparatorChar));
        if(root.Length==0)root=modelDirectory;
        modelPath.Text=$"{root}   ·   {RequiredModels}";
        tips.SetToolTip(modelPath,modelDirectory);
    }
    void DiscoverDevices() {
        if(adapters.Count>0)return;
        try {
            adapters=OpenOcrEngine.GetVulkanDevices();
            if(adapters.Count==0){state.Text="未发现可用的 Vulkan 显卡，当前使用 CPU";return;}
            backend.Items.Add("Vulkan · 自动选择显卡");
            foreach(var d in adapters)backend.Items.Add($"GPU {d.Index} · {d.Name}");
        } catch(Exception e){state.Text="显卡查询失败 · "+e.Message;}
    }
    async Task StartRecognition() {
        if(busy || viewer.Photo==null)return;
        if(!engine.Ready) {
            if(MissingFile(modelDirectory) is string file) {
                state.Text=$"缺少 {file}，请选择模型目录";
                if(smoke)return;
                using var dialog=new FolderBrowserDialog{
                    Description=$"未找到 {file}，请选择 OpenOCRv2 根目录（含所选模型子目录）"};
                if(dialog.ShowDialog()!=DialogResult.OK)return;
                await LoadModel(dialog.SelectedPath);
            } else await LoadModel(modelDirectory);
            if(cancel || closing || !engine.Ready)return;
        }
        await Execute();
    }

    public MainForm() {
        Text="lw.OpenOCR Studio   ·   OpenOCRv2";
        Font=new Font("Microsoft YaHei UI",10);
        Size=new Size(1140,690);
        MinimumSize=new Size(980,520);
        StartPosition=FormStartPosition.CenterScreen;
        BackColor=Color.White;
        ForeColor=Color.FromArgb(31,52,76);
        AllowDrop=KeyPreview=true;
        var layout=new TableLayoutPanel{Dock=DockStyle.Fill,Padding=new Padding(16),ColumnCount=1,RowCount=6};
        for(int i=0;i<6;i++) layout.RowStyles.Add(new RowStyle(i==3?SizeType.Percent:SizeType.AutoSize,100));
        layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));
        Controls.Add(layout);
        threads.Items.AddRange(["1","2","3","4","5","6","7","8"]);
        threads.SelectedIndex=Math.Min(4,Environment.ProcessorCount)-1;
        threads.SelectedIndexChanged+=(_,_)=>{
            if(OnGpu || busy)return;
            if(!IsLine)ConfigurationChanged();
            state.Text=IsLine?$"已为整图和检测选择 {threads.SelectedItem} 线程，当前单行使用 1 线程":
                $"CPU 最多使用 {WorkerCount} 线程   ·   {ImageHint()}";
        };
        modes.Items.AddRange(["单行识别","仅检测","整图识别"]);
        modes.SelectedIndex=2;
        decoder.Items.AddRange(["CTC · 并行解码","AR · 自回归"]);
        decoder.SelectedIndex=0;
        backend.Items.Add("CPU · FP32");
        backend.SelectedIndex=0;
        backend.DropDown+=(_,_)=>DiscoverDevices();
        foreach(var box in new[]{backend,modes,decoder})box.SelectedIndexChanged+=(_,_)=>ConfigurationChanged();
        tips.SetToolTip(threads,"整图识别和仅检测的 CPU 工作线程上限。单行图片只分配一个识别任务。");
        tips.SetToolTip(modes,"整图识别自动定位文字。仅检测输出区域和分数。单行识别适用于已裁剪的一行文字。");
        tips.SetToolTip(decoder,"CTC 并行预测字符，AR 逐个生成字符。两者使用不同的识别模型。");
        var header=new TableLayoutPanel{Dock=DockStyle.Fill,RowCount=1,ColumnCount=8,Margin=new Padding(0,0,0,6)};
        header.Height=Font.Height+20;
        var fields=new Control[]{Caption("设备"),backend,Caption("模式"),modes,decodeLabel,decoder,threadLabel,threads};
        for(int i=0;i<fields.Length;i++){
            header.ColumnStyles.Add(i==1?new ColumnStyle(SizeType.Percent,100):new ColumnStyle(SizeType.AutoSize));
            if(i>0 && i%2==0)fields[i].Margin=new Padding(14,3,3,3);
            header.Controls.Add(fields[i],i,0);
        }
        foreach(var box in new[]{backend,modes,decoder,threads}){
            box.Anchor=AnchorStyles.Left;
            box.DrawMode=DrawMode.OwnerDrawFixed;
            box.ItemHeight=Font.Height+5;
            box.DrawItem+=DrawChoice;
        }
        backend.Anchor=AnchorStyles.Left|AnchorStyles.Right;
        layout.Controls.Add(header,0,0);
        layout.Controls.Add(actions,0,1);
        var pathRow=new TableLayoutPanel{Dock=DockStyle.Fill,ColumnCount=3,RowCount=1};
        pathRow.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
        pathRow.Height=Font.Height+12;
        pathRow.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));
        pathRow.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
        pathRow.Controls.Add(modelState,0,0);
        pathRow.Controls.Add(modelPath,1,0);
        pathRow.Controls.Add(scope,2,0);
        modelPath.Margin=new Padding(3,0,3,0);
        layout.Controls.Add(pathRow,0,2);
        var split=new SplitContainer{Dock=DockStyle.Fill,Size=new Size(1000,400),SplitterDistance=590,SplitterWidth=7};
        split.Panel1.Controls.Add(viewer);
        textTab.Controls.Add(text);
        detailsTab.Controls.Add(table);
        tabs.TabPages.Add(textTab);
        tabs.TabPages.Add(detailsTab);
        table.Columns.Add("id","序号");
        table.Columns.Add("value","文字");
        table.Columns.Add("score","识别分数");
        table.Columns.Add("det","检测分数");
        table.EnableHeadersVisualStyles=false;
        table.ColumnHeadersDefaultCellStyle.BackColor=Color.FromArgb(234,240,248);
        table.ColumnHeadersDefaultCellStyle.ForeColor=ForeColor;
        table.ColumnHeadersDefaultCellStyle.SelectionBackColor=table.ColumnHeadersDefaultCellStyle.BackColor;
        table.ColumnHeadersDefaultCellStyle.SelectionForeColor=ForeColor;
        table.DefaultCellStyle.SelectionBackColor=Color.FromArgb(213,231,254);
        table.DefaultCellStyle.SelectionForeColor=ForeColor;
        table.RowTemplate.Height=Font.Height+12;
        table.Columns[1].DefaultCellStyle.WrapMode=DataGridViewTriState.True;
        table.AutoSizeRowsMode=DataGridViewAutoSizeRowsMode.DisplayedCells;
        table.DefaultCellStyle.Padding=new Padding(2,4,2,4);
        table.GridColor=Color.FromArgb(223,230,239);
        table.CellBorderStyle=DataGridViewCellBorderStyle.SingleHorizontal;
        table.BorderStyle=BorderStyle.None;
        table.ColumnHeadersDefaultCellStyle.WrapMode=DataGridViewTriState.False;
        table.ColumnHeadersDefaultCellStyle.Padding=new Padding(2,6,2,6);
        table.ColumnHeadersHeightSizeMode=DataGridViewColumnHeadersHeightSizeMode.AutoSize;
        table.Columns[0].MinimumWidth=58;
        table.Columns[2].MinimumWidth=92;
        table.Columns[3].MinimumWidth=92;
        table.Columns[1].FillWeight=260;
        foreach(DataGridViewColumn column in table.Columns)column.SortMode=DataGridViewColumnSortMode.NotSortable;
        table.MultiSelect=false;
        table.SelectionMode=DataGridViewSelectionMode.FullRowSelect;
        table.SelectionChanged+=(_,_)=>viewer.Highlight(table.SelectedRows.Count==0?-1:table.SelectedRows[0].Index);
        viewer.Picked+=i=>{if(i<table.Rows.Count){table.CurrentCell=table.Rows[i].Cells[DetectOnly?0:1];tabs.SelectedTab=detailsTab;}};
        split.Panel2.Controls.Add(tabs);
        layout.Controls.Add(split,0,3);
        var footer=new TableLayoutPanel{Dock=DockStyle.Fill,RowCount=1,ColumnCount=2};
        footer.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
        footer.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));
        files.WrapContents=false;
        files.AutoSizeMode=AutoSizeMode.GrowAndShrink;
        footer.Height=Font.Height+30;
        footer.Controls.Add(files,0,0);
        footer.Controls.Add(state,1,0);
        layout.Controls.Add(footer,0,4);
        layout.Controls.Add(timing,0,5);
        var openImage=new Button{Text="打开图片"};
        Add(actions,openImage,Open);
        ActiveControl=openImage;
        Add(actions,"粘贴",Paste);
        Add(actions,"单行样例",()=>{modes.SelectedIndex=0;SetImage(ImageLoader.Sample());});
        Add(actions,clear,()=>SetImage(null));
        var chooseModel=new Button{Text="模型目录",Margin=new Padding(19,3,3,3)};
        Add(actions,chooseModel,SelectModel);
        Add(actions,"加载模型",async ()=>await LoadModel(modelDirectory));
        Add(actions,release,()=>{engine.Unload();ClearOutput();state.Text="模型已释放";});
        run.Margin=new Padding(19,3,3,3);
        actions.Controls.Add(run);
        actions.Controls.Add(stop);
        foreach(Button button in actions.Controls)StyleButton(button);
        AcceptButton=run;
        tips.SetToolTip(chooseModel,"选择 OpenOCRv2 根目录并加载当前模式的模型");
        tips.SetToolTip(release,"释放已加载的模型并清除结果，保留当前图片");
        tips.SetToolTip(stop,"请求取消，当前推理返回后丢弃结果");
        run.Click+=async (_,_)=>await (lastRun=StartRecognition());
        stop.Click+=(_,_)=>{cancel=true;stop.Enabled=false;state.Text="等待当前调用结束…";};
        Add(files,"适应窗口",()=>viewer.Center(true));
        Add(files,"100%",()=>viewer.Center(false));
        Add(files,copyText,()=>{Clipboard.SetText(text.Text);state.Text="已复制识别文本";});
        Add(files,saveText,()=>Export(false));
        Add(files,saveJson,()=>Export(true));
        foreach(Button button in files.Controls)StyleButton(button);
        timing.TextChanged+=(_,_)=>tips.SetToolTip(timing,timing.Text);
        state.TextChanged+=(_,_)=>tips.SetToolTip(state,state.Text);
        state.Text=ImageHint();
        modelDirectory=Path.Combine(AppContext.BaseDirectory,"models","OpenOCRv2");
        try {
            var saved=SettingsService.Load(modelDirectory);
            if(!Directory.Exists(modelDirectory) && Directory.Exists(saved))modelDirectory=saved;
        } catch(Exception e) { state.Text=e.Message; }
        KeyDown+=(_,e)=>{if(!busy && e.Control && e.KeyCode==Keys.V){ e.SuppressKeyPress=true; Safe(Paste); }};
        DragEnter+=(_,e)=>e.Effect=!busy && e.Data?.GetDataPresent(DataFormats.FileDrop)==true?DragDropEffects.Copy:DragDropEffects.None;
        DragDrop+=(_,e)=>{if(!busy && e.Data?.GetData(DataFormats.FileDrop) is string[] {Length:>0} a)
            Safe(()=>SetImage(ImageLoader.Load(a[0])));};
        FormClosing+=(_,e)=>{if(busy){e.Cancel=true;closing=cancel=true;state.Text="正在结束任务…";}};
        FormClosed+=(_,_)=>{if(!tabs.TabPages.Contains(textTab))textTab.Dispose();tips.Dispose();engine.Dispose();};
        ClearOutput();
    }

    void Safe(Action a) {try{a();}catch(Exception e){state.Text=e.Message;}}
    static void DrawChoice(object? sender,DrawItemEventArgs e) {
        var box=(ComboBox)sender!;
        e.DrawBackground();
        int i=e.Index<0?box.SelectedIndex:e.Index;
        if(i>=0 && i<box.Items.Count){
            var area=Rectangle.Inflate(e.Bounds,-4,0);
            TextRenderer.DrawText(e.Graphics,box.GetItemText(box.Items[i]),box.Font,area,
                box.Enabled?e.ForeColor:SystemColors.GrayText,
                TextFormatFlags.SingleLine|TextFormatFlags.VerticalCenter|TextFormatFlags.NoPrefix|TextFormatFlags.EndEllipsis);
        }
        e.DrawFocusRectangle();
    }
    void StyleButton(Button b) {
        b.AutoSize=false;
        b.FlatStyle=FlatStyle.Flat;
        void PaintState() {
            b.FlatAppearance.BorderColor=b.Enabled?Color.FromArgb(192,207,224):Color.FromArgb(230,234,240);
            b.ForeColor=b.Enabled?ForeColor:Color.FromArgb(136,146,160);
            b.BackColor=b.Enabled?Color.FromArgb(245,248,252):Color.FromArgb(249,250,252);
        }
        PaintState();
        if(b!=run)b.EnabledChanged+=(_,_)=>PaintState();
        b.Size=new Size(Math.Max(72,TextRenderer.MeasureText(b.Text,Font).Width+20),Font.Height+16);
    }
    void Add(FlowLayoutPanel panel,string label,Action action)=>Add(panel,new Button{Text=label},action);
    void Add(FlowLayoutPanel panel,Button b,Action action) {
        b.Click+=(_,_)=>Safe(action);
        panel.Controls.Add(b);
    }
    void ClearOutput() {
        viewer.ShowRegions(null);
        result=null;
        text.Clear();
        table.Rows.Clear();
        timing.Text=DetectOnly?"仅检测文字区域。可在明细中查看检测分数，或导出 JSON 坐标。":
            IsLine?"请使用裁剪好的单行文字图片。文档或多行图片请切换到整图识别。":"整图识别会自动定位并识别文字。点击图片中的文字框可查看对应明细。";
        RefreshControls();
    }
    void SetImage(Bitmap? b) {
        viewer.Replace(b);
        ClearOutput();
        state.Text=b==null?"已清空":ImageHint();
    }
    void Open() {
        using var d=new OpenFileDialog{Filter="图片|*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff"};
        if(d.ShowDialog()==DialogResult.OK) SetImage(ImageLoader.Load(d.FileName));
    }
    void Paste() {
        using var image=Clipboard.GetImage();
        PasteImage(image);
    }
    void PasteImage(Image? image) {
        if(image==null) throw new InvalidOperationException("剪贴板没有图片");
        SetImage(ImageLoader.ConvertImage(image));
    }
    async void SelectModel() {
        using var d=new FolderBrowserDialog{Description=$"请选择 OpenOCRv2 根目录，当前模式需要 {RequiredModels} 子目录"};
        if(d.ShowDialog()==DialogResult.OK) await LoadModel(d.SelectedPath);
    }
    async Task Job(string title,Func<Task> work) {
        if(busy) return;
        busy=true;
        cancel=false;
        ClearOutput();
        state.Text=title;
        var sw=Stopwatch.StartNew();
        using var timer=new System.Windows.Forms.Timer{Interval=500};
        timer.Tick+=(_,_)=>{if(!cancel)state.Text=$"{title} {sw.Elapsed.TotalSeconds:F0} 秒";};
        timer.Start();
        try { await work(); if(cancel) state.Text="任务已取消"; }
        catch(Exception e) { state.Text=e.Message; }
        finally {
            timer.Stop();
            busy=false;
            RefreshControls();
            if(closing) BeginInvoke(new Action(Close));
        }
    }
    Task LoadModel(string path)=>Job("加载中…",async ()=>{
        var sw=Stopwatch.StartNew();
        if(MissingFile(path) is string missing)
            throw new FileNotFoundException($"缺少 {missing}，请选择 OpenOCRv2 根目录");
        if(!await engine.LoadAsync(path,()=>cancel,Mode,WorkerCount,OnGpu?OcrBackend.Vulkan:OcrBackend.Cpu,DeviceIndex)) return;
        modelDirectory=path;
        state.Text=$"{engine.Info.Name} 已加载 · {sw.ElapsedMilliseconds} ms";
        if(smoke) return;
        SettingsService.Save(path);
    });
    Task Execute()=>Job(DetectOnly?"检测中…":"识别中…",async ()=>{
        var pixels=ImageLoader.Snapshot(viewer.Photo!);
        var value=await engine.RunAsync(pixels);
        if(cancel)return;
        result=value;
        text.Text=DetectOnly?"":string.Join(Environment.NewLine,value.Items.Select(x=>x.Text));
        viewer.ShowRegions(value.Items);
        foreach(var line in value.Items)
            table.Rows.Add(table.Rows.Count+1,line.Text,DetectOnly?"":line.RecScore.ToString("P3"),line.DetScore?.ToString("P3")??"");
        int count=value.Items.Count;
        state.Text=count==0?"未检测到文字区域，请检查图片或尝试单行识别":
            DetectOnly?$"检测到 {count} 个文字区域":string.IsNullOrWhiteSpace(text.Text)?"未识别出文字":
            IsLine?$"识别分数 {value.Items[0].RecScore:P2}":$"识别完成   ·   {count} 个文字区域";
        tabs.SelectedTab=DetectOnly?detailsTab:textTab;
        var t=value.Timing;
        string device=OnGpu?$"Vulkan · {engine.Info.Name}":$"CPU · {WorkerCount} 线程";
        string stages=IsLine?"":$"    检测 {t.DetectionMs:F1}";
        if(!DetectOnly) {
            if(!IsLine)stages+=$"    裁剪 {t.CropMs:F1}";
            string label=!OnGpu && !IsLine && WorkerCount>1?"识别线程累计":"识别";
            stages+=$"    {label} {t.PreprocessMs+t.EncoderMs+t.HeadMs+t.DecodeMs:F1}";
        }
        timing.Text=$"{device}    推理总耗时 {t.TotalMs:F1} ms    分项 (ms){stages}";
    });
    void Export(bool json) {
        if(result==null) throw new InvalidOperationException("请先识别");
        using var d=new SaveFileDialog{Filter=json?"JSON|*.json":"TXT|*.txt"};
        if(d.ShowDialog()==DialogResult.OK)
            {SaveResult(d.FileName,json);state.Text="已导出 "+Path.GetFileName(d.FileName);}
    }
    void SaveResult(string path,bool json) {
        if(result==null) throw new InvalidOperationException("请先识别");
        ExportService.Save(path,json,modelDirectory,result,Mode,engine.Info);
    }
}
