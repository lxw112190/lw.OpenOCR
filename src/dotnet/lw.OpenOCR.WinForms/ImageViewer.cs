using System.Drawing.Imaging;
using System.Runtime.InteropServices;
namespace lw.OpenOCR.WinForms;

sealed class ImageViewer : Control {
    public Bitmap? Photo {get;private set;}
    IReadOnlyList<OcrItem>? regions;
    int selected=-1;
    bool singleLine;
    public bool SingleLine {
        set {if(singleLine!=value){singleLine=value;Invalidate();}}
    }
    public event Action<int>? Picked;
    public void Highlight(int index){selected=index;Invalidate();}
    public void ShowRegions(IReadOnlyList<OcrItem>? items){regions=items;Highlight(-1);}
    PointF[] Points(OcrPoint[] points)=>points.Select(p=>new PointF(offset.X+scale*p.X,offset.Y+scale*p.Y)).ToArray();
    protected override void OnMouseClick(MouseEventArgs e){
        base.OnMouseClick(e);
        if(regions==null || e.Button!=MouseButtons.Left)return;
        for(int i=0;i<regions.Count;i++){
            if(regions[i].Quad is not {} q)continue;
            using var path=new System.Drawing.Drawing2D.GraphicsPath();
            path.AddPolygon(Points(q));
            if(path.IsVisible(e.Location)){Picked?.Invoke(i);return;}
        }
    }
    float scale=1;
    PointF offset;
    Point last;
    bool fit=true;
    public ImageViewer() {
        Dock=DockStyle.Fill;
        DoubleBuffered=true;
        ResizeRedraw=true;
        BackColor=Color.FromArgb(231,237,243);
        Cursor=Cursors.Default;
    }
    public void Replace(Bitmap? next) {
        Photo?.Dispose();
        Photo=next;
        Cursor=next==null?Cursors.Default:Cursors.Hand;
        Center(true);
    }
    float FitScale(Bitmap img) {
        float w=Math.Max(1,ClientSize.Width-24), h=Math.Max(1,ClientSize.Height-24);
        return Math.Min(w/img.Width,h/img.Height);
    }
    void ClampView() {
        if(Photo is not {} img)return;
        float dx=ClientSize.Width-img.Width*scale,dy=ClientSize.Height-img.Height*scale;
        offset=new(dx>=0?dx/2:Math.Min(0,Math.Max(offset.X,dx)),
                   dy>=0?dy/2:Math.Min(0,Math.Max(offset.Y,dy)));
    }
    public void Center(bool auto) {
        fit=auto;
        if(Photo is {} img){
            scale=auto?FitScale(img):1;
            offset=new((ClientSize.Width-img.Width*scale)/2,(ClientSize.Height-img.Height*scale)/2);
        }
        Invalidate();
    }
    protected override void OnResize(EventArgs e) {
        base.OnResize(e);
        if(fit)Center(true);
        else ClampView();
    }
    protected override void OnMouseDoubleClick(MouseEventArgs e) {
        base.OnMouseDoubleClick(e);
        if(e.Button==MouseButtons.Left)Center(true);
    }
    protected override void OnMouseWheel(MouseEventArgs e) {
        if(Photo is not {} img || e.Delta==0)return;
        float next=scale*(e.Delta>0?1.2f:1/1.2f);
        if(e.Delta<0 && next<=FitScale(img)){Center(true);return;}
        next=Math.Min(next,Math.Max(100,FitScale(img)));
        offset=new(e.X-(e.X-offset.X)*next/scale,e.Y-(e.Y-offset.Y)*next/scale);
        scale=next;
        fit=false;
        ClampView();
        Invalidate();
    }
    protected override void OnMouseDown(MouseEventArgs e) { Focus(); last=e.Location; }
    protected override void OnMouseMove(MouseEventArgs e) {
        if(fit || e.Button!=MouseButtons.Left || !Capture) return;
        offset=new(offset.X+e.X-last.X,offset.Y+e.Y-last.Y);
        last=e.Location;
        ClampView();
        Invalidate();
    }
    protected override void OnPaint(PaintEventArgs e) {
        if(Photo is {} img){
            var rect=new RectangleF(offset.X,offset.Y,img.Width*scale,img.Height*scale);
            e.Graphics.DrawImage(img,rect,new RectangleF(0,0,img.Width,img.Height),GraphicsUnit.Pixel);
        }
        else {
            var flags=TextFormatFlags.HorizontalCenter|TextFormatFlags.VerticalCenter|TextFormatFlags.SingleLine;
            using var heading=new Font(Font.FontFamily,14,FontStyle.Bold);
            int mid=Height/2;
            TextRenderer.DrawText(e.Graphics,singleLine?"拖入单行文字图片":"拖入图片到这里",heading,
                new Rectangle(0,mid-38,Width,38),Color.FromArgb(44,74,111),flags);
            TextRenderer.DrawText(e.Graphics,"打开图片  ·  Ctrl + V 粘贴",Font,
                new Rectangle(0,mid+3,Width,32),Color.FromArgb(74,99,129),flags);
        }
        if(regions==null)return;
        using var normal=new Pen(Color.Crimson,1.5f);
        using var active=new Pen(Color.DodgerBlue,3);
        for(int i=0;i<regions.Count;i++)
            if(regions[i].Polygon is {} p)e.Graphics.DrawPolygon(i==selected?active:normal,Points(p));
    }
    protected override void Dispose(bool disposing) {
        if(disposing) Photo?.Dispose();
        base.Dispose(disposing);
    }
}
