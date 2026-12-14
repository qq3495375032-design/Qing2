using System;
using System.Drawing;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading.Tasks;
using System.Windows.Forms;
using Microsoft.Web.WebView2.WinForms;
using Microsoft.Web.WebView2.Core;

class Entry {
    [DllImport("user32.dll")] static extern bool SetProcessDpiAwarenessContext(IntPtr ctx);
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode)] static extern bool SetDllDirectory(string path);
    [STAThread] static void Main(string[] args) {
        SetProcessDpiAwarenessContext(new IntPtr(-4));
        SetDllDirectory(args[0]);
        AppDomain.CurrentDomain.AssemblyResolve += (sender, request) => {
            string name=new AssemblyName(request.Name).Name;
            if(name!="Microsoft.Web.WebView2.WinForms" && name!="Microsoft.Web.WebView2.Core") return null;
            return Assembly.LoadFrom(Path.Combine(args[0], name+".dll"));
        };
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        try { Run(args); } catch(Exception e) { Console.Error.WriteLine("AVA UI: "+e.GetType().Name); Environment.ExitCode=1; }
    }
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    static void Run(string[] args) { Application.Run(new GlassHost(args)); }
}

class GlassHost : Form {
    [DllImport("dwmapi.dll")] static extern int DwmSetWindowAttribute(IntPtr hwnd,int key,ref int val,int size);
    WebView2 view=new WebView2();
    readonly string[] options;
    readonly bool testing;
    const string local="https://ava.localhost/index.html";
    public GlassHost(string[] args) {
        options=args;
        testing=args.Length>3;
        Text="AVA   ·   5.14.4.2";
        ShowIcon=false;
        BackColor=Color.FromArgb(21,24,33);
        StartPosition=FormStartPosition.CenterScreen;
        var area=Screen.PrimaryScreen.WorkingArea;
        float scale;
        using(var g=Graphics.FromHwnd(IntPtr.Zero)) scale=g.DpiX/96;
        MinimumSize=new Size(Math.Min(area.Width,(int)(900*scale)),Math.Min(area.Height,(int)(610*scale)));
        Size=new Size(Math.Min(area.Width,(int)(1370*scale)),Math.Min(area.Height,(int)(888*scale)));
        if (testing){Opacity=0;ShowInTaskbar=false;FormBorderStyle=FormBorderStyle.None;ClientSize=new Size(2560,1600);}
        view.Dock=DockStyle.Fill;
        view.DefaultBackgroundColor=BackColor;
        Controls.Add(view);
        Shown+=Init;
    }
    async void Init(object sender,EventArgs evt) {
        try {
            int dark=1,corners=2,caption=0x211815;
            DwmSetWindowAttribute(Handle,20,ref dark,4);
            DwmSetWindowAttribute(Handle,33,ref corners,4);
            DwmSetWindowAttribute(Handle,35,ref caption,4);
            view.CreationProperties=new CoreWebView2CreationProperties {
                UserDataFolder=options[2],IsInPrivateModeEnabled=true,
                AdditionalBrowserArguments="--disable-background-networking --disable-sync --disable-features=msEdgeSidebarV2 --disable-breakpad"
            };
            await view.EnsureCoreWebView2Async(null);
            var core=view.CoreWebView2;
            var cfg=core.Settings;
            cfg.AreDevToolsEnabled=false; cfg.IsStatusBarEnabled=false;
            cfg.AreDefaultContextMenusEnabled=false;cfg.AreHostObjectsAllowed=false;
            cfg.IsPasswordAutosaveEnabled=false;cfg.IsGeneralAutofillEnabled=false;
            cfg.IsSwipeNavigationEnabled=false;cfg.AreBrowserAcceleratorKeysEnabled=false;
            core.SetVirtualHostNameToFolderMapping("ava.localhost",options[1],CoreWebView2HostResourceAccessKind.Deny);
            core.NavigationStarting+=(o,e)=>{if(e.Uri!=local)e.Cancel=true;};
            core.FrameNavigationStarting+=(o,e)=>{e.Cancel=true;};
            core.NewWindowRequested+=(o,e)=>{e.Handled=true;};
            core.DownloadStarting+=(o,e)=>{e.Cancel=true;};
            core.PermissionRequested+=(o,e)=>{e.State=CoreWebView2PermissionState.Deny;};
            core.ProcessFailed+=(o,e)=>Close();
            var output=new StreamWriter(Console.OpenStandardOutput(),new UTF8Encoding(false)){AutoFlush=true};
            core.WebMessageReceived+=async (o,e)=>{
                if(e.Source!=local)return;
                string json=e.WebMessageAsJson;
                if(testing && json.Contains("renderFixture")) {
                    string file=json.Contains("demo")?"demo.png":json.Contains("memory")?"memory.png":json.Contains("evidence")?"evidence.png":"welcome.png";
                    using(var stream=File.Create(Path.Combine(options[3],file)))
                        await core.CapturePreviewAsync(CoreWebView2CapturePreviewImageFormat.Png,stream);
                    return;
                }
                try {if(json.Length<65536)output.WriteLine(json.Replace("\r","").Replace("\n",""));}
                catch {Close();}
            };
            var input=new StreamReader(Console.OpenStandardInput(),Encoding.UTF8);
            if(testing){
                core.NavigationCompleted+=(o,e)=>Console.Error.WriteLine("Navigation: "+e.IsSuccess+" "+e.WebErrorStatus);
                var timer=new System.Windows.Forms.Timer{Interval=27000};
                timer.Tick+=(o,e)=>{timer.Stop();Close();};
                timer.Start();
            }
            core.Navigate(local);
            while(!IsDisposed) {
                string json=await Task.Run(()=>input.ReadLine());
                if(json==null)break;
                if(!IsDisposed && core.Source==local)core.PostWebMessageAsJson(json);
            }
            Close();
        } catch(Exception err) {
            if(!IsDisposed){Console.Error.WriteLine("WebView2 "+err.GetType().Name+" "+err.HResult);Environment.ExitCode=1;Close();}
        }
    }
}
