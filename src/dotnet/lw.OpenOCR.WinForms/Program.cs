namespace lw.OpenOCR.WinForms;

static class Program {
    [STAThread]
    static int Main(string[] args) {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        using var form=new MainForm();
        if(args.Length==3 && args[0]=="--smoke")
            form.Shown+=async (_,_)=>await form.Smoke(args[1],args[2]);
        if(args.Length==2 && args[0]=="--sample-smoke")
            form.Shown+=async (_,_)=>await form.SampleSmoke(args[1]);
        if((args.Length==4 || (args.Length==5 && args[4]=="--vulkan")) && (args[0]=="--page-smoke" || args[0]=="--ar-smoke"))
            form.Shown+=async (_,_)=>await form.PageSmoke(args[1],args[2],args[3],args[0]=="--ar-smoke",args.Length==5);
        Application.Run(form);
        return Environment.ExitCode;
    }
}
