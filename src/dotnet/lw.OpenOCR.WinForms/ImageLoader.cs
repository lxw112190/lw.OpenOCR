using System.Drawing.Imaging;
using System.Runtime.InteropServices;
namespace lw.OpenOCR.WinForms;

static class ImageLoader {
    public const string SampleText="测试2026";
    public static Bitmap Sample() {
        using var font=new Font("Microsoft YaHei UI",32,FontStyle.Regular,GraphicsUnit.Pixel);
        var flags=TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix | TextFormatFlags.SingleLine;
        var size=TextRenderer.MeasureText(SampleText,font,Size.Empty,flags);
        using var bitmap=new Bitmap(size.Width+16,size.Height+12,System.Drawing.Imaging.PixelFormat.Format24bppRgb);
        using(var g=Graphics.FromImage(bitmap)) {
            g.Clear(Color.White);
            TextRenderer.DrawText(g,SampleText,font,new Point(8,6),Color.Black,flags);
        }
        return bitmap.Clone(new Rectangle(Point.Empty,bitmap.Size),bitmap.PixelFormat);
    }
    public static Bitmap Load(string path) {
        if(new FileInfo(path).Length>64L*1024*1024) throw new IOException("文件超过 64 MiB");
        Image input;
        try { input=Image.FromFile(path); }
        catch(Exception e) when(e is ExternalException or ArgumentException or OutOfMemoryException) {
            throw new InvalidDataException("无法解码图片，请检查格式、文件完整性和可用内存",e);
        }
        using(input) return ConvertImage(input);
    }
    public static Bitmap ConvertImage(Image input) {
        if((long)input.Width*input.Height>40000000) throw new IOException("图片超过 4000 万像素，请缩小图片或分区裁剪后重试");
        if(input.PropertyIdList.Contains(274) && input.GetPropertyItem(274)?.Value is {Length:>=2} exif) {
            var op=BitConverter.ToUInt16(exif,0) switch {
                2=>RotateFlipType.RotateNoneFlipX,3=>RotateFlipType.Rotate180FlipNone,
                4=>RotateFlipType.RotateNoneFlipY,5=>RotateFlipType.Rotate90FlipX,
                6=>RotateFlipType.Rotate90FlipNone,7=>RotateFlipType.Rotate270FlipX,
                8=>RotateFlipType.Rotate270FlipNone,_=>RotateFlipType.RotateNoneFlipNone
            };
            input.RotateFlip(op);
        }
        var copy=new Bitmap(input.Width,input.Height,System.Drawing.Imaging.PixelFormat.Format24bppRgb);
        try {
            using var g=Graphics.FromImage(copy);
            g.Clear(Color.White);
            // Explicit pixel rectangles avoid DPI-dependent clipping on scans.
            g.DrawImage(input,new Rectangle(0,0,copy.Width,copy.Height),
                0,0,input.Width,input.Height,GraphicsUnit.Pixel);
            return copy;
        } catch { copy.Dispose(); throw; }
    }
    public static PixelBuffer Snapshot(Bitmap image) {
        int stride=checked(3*image.Width);
        byte[] pixels=new byte[checked(stride*image.Height)];
        var data=image.LockBits(new Rectangle(0,0,image.Width,image.Height),ImageLockMode.ReadOnly,image.PixelFormat);
        try {
            for(int y=0;y<image.Height;y++)
                Marshal.Copy(data.Scan0+y*data.Stride,pixels,y*stride,stride);
        } finally { image.UnlockBits(data); }
        return new(pixels,image.Width,image.Height,stride,PixelFormat.Bgr8);
    }
}
