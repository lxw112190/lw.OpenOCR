#include "det.h"
#include <algorithm>
#include <atomic>
#include <cmath>
namespace lw::det {
namespace {
float dist(P a,P b){return std::hypot(a.x-b.x,a.y-b.y);}
int width(const Quad& q){return int(std::max(dist(q[0],q[1]),dist(q[2],q[3])));}
int height(const Quad& q){return int(std::max(dist(q[0],q[3]),dist(q[1],q[2])));}
void cubic(double x,double* a){
    constexpr double A=-.75;
    double t=x+1;
    a[0]=((A*t-5*A)*t+8*A)*t-4*A;
    a[1]=((A+2)*x-(A+3))*x*x+1;
    t=1-x;
    a[2]=((A+2)*t-(A+3))*t*t+1;
    a[3]=1-a[0]-a[1]-a[2];
}
}
// A minimum-area rectangle has a side parallel to a hull edge.
// For 14 points all pair directions are cheap to test.
bool corners(Region& z,int w,int h){
    double best=1e100;
    auto& q=z.quad;
    for(auto a:z.polygon)for(auto b:z.polygon){
        double u=b.x-a.x,v=b.y-a.y,r=std::hypot(u,v);
        if(r<1e-7)continue;
        u/=r;v/=r;
        double l=1e20,t=l,right=-l,bottom=-l;
        for(auto p:z.polygon){
            double x=p.x*u+p.y*v,y=p.y*u-p.x*v;
            l=std::min(x,l);right=std::max(x,right);
            t=std::min(y,t);bottom=std::max(y,bottom);
        }
        double area=(right-l)*(bottom-t);
        if(area>=best)continue;
        best=area;
        auto point=[&](double x,double y){return P{float(x*u-y*v),float(x*v+y*u)};};
        q={point(l,t),point(right,t),point(right,bottom),point(l,bottom)};
    }
    if(best==1e100||width(q)<2||height(q)<2)return false;
    std::stable_sort(q.begin(),q.end(),[](P a,P b){return a.x<b.x;});
    if(q[0].y>q[1].y)std::swap(q[0],q[1]);
    if(q[2].y>q[3].y)std::swap(q[2],q[3]);
    std::rotate(q.begin()+1,q.begin()+2,q.end());
    for(auto& p:q){
        p.x=std::clamp(p.x,0.f,float(w-1));
        p.y=std::clamp(p.y,0.f,float(h-1));
    }
    double area=0;
    for(int i=0;i<4;i++)area+=double(q[i].x)*q[(i+1)%4].y-double(q[i].y)*q[(i+1)%4].x;
    return std::abs(area)>=2&&width(q)>=2&&height(q)>=2;
}

static size_t patch_bytes(int w,int h){
    if(w<2||h<2||size_t(w)>40000000/size_t(h))throw std::invalid_argument("crop dimensions");
    return size_t(w)*h*3;
}

std::vector<Patch> crop_batch(const rec::Crop& im,const Region* regions,size_t count,
                              CpuPool& pool,size_t budget){
    // Admit one oversized crop alone so even a large valid line makes progress.
    size_t n=0;
    while(n<count){
        const auto& q=regions[n].quad;
        size_t bytes=patch_bytes(width(q),height(q));
        if(bytes>budget && n)break;
        ++n;
        if(bytes>=budget)break;
        budget-=bytes;
    }
    std::vector<Patch> patches(n);
    std::atomic<size_t> next{0};
    pool.run(int(std::min(n,size_t(pool.size()))),[&](int,int){
        for(;;){
            size_t i=next.fetch_add(1,std::memory_order_relaxed);
            if(i>=n)break;
            LW_SCOPE("crop");
            patches[i]=crop(im,regions[i].quad);
        }
    });
    return patches;
}

Patch crop(const rec::Crop& im,const Quad& q){
    int w=width(q),h=height(q);
    const size_t bytes=patch_bytes(w,h);
    bool rotate=2*h>=3*w;
    Patch out{rotate?h:w,rotate?w:h,std::vector<uint8_t>(bytes)};
    // Inverse perspective transform from the unit square.
    double a=q[1].x-q[2].x,b=q[3].x-q[2].x,c=q[1].y-q[2].y,d=q[3].y-q[2].y;
    double rx=q[0].x-q[1].x+q[2].x-q[3].x,ry=q[0].y-q[1].y+q[2].y-q[3].y;
    double det=a*d-b*c;
    if(std::abs(det)<1e-10)throw std::runtime_error("degenerate crop");
    double g=(rx*d-b*ry)/det,f=(a*ry-rx*c)/det;
    // The map already quantizes both coordinates to 1/32 of a pixel.
    static const auto table=[]{
        std::array<std::array<double,4>,32> rows{};
        for(int i=0;i<32;i++)cubic(i/32.,rows[i].data());
        return rows;
    }();
    for(int y=0;y<h;y++)for(int x=0;x<w;x++){
        double u=double(x)/w,v=double(y)/h,z=1+g*u+f*v;
        auto map=[&](double p,double r,double s,int bound){
            double val=(p*(1-u-v)+(g+1)*r*u+(f+1)*s*v)/z;
            if(!std::isfinite(val))throw std::runtime_error("invalid crop coordinate");
            return std::nearbyint(std::clamp(val,-2.,double(bound+1))*32)/32;
        };
        double sx=map(q[0].x,q[1].x,q[3].x,im.w),sy=map(q[0].y,q[1].y,q[3].y,im.h);
        int ix=int(std::floor(sx)),iy=int(std::floor(sy));
        const auto& wx=table[int((sx-ix)*32)];
        const auto& wy=table[int((sy-iy)*32)];
        int dst=rotate?(w-1-x)*h+y:y*w+x;
        const bool gray=im.format==rec::Format::Gray;
        const int channels=gray?1:3;
        int offsets[4];
        for(int i=0;i<4;i++)offsets[i]=channels*std::clamp(ix+i-1,0,im.w-1);
        double r=0,gc=0,bc=0;
        for(int j=0;j<4;j++){
            auto row=im.data+size_t(std::clamp(iy+j-1,0,im.h-1))*im.stride;
            for(int i=0;i<4;i++){
                auto pixel=row+offsets[i];
                double weight=wx[i]*wy[j];
                r+=weight*pixel[0];
                if(!gray){
                    gc+=weight*pixel[1];
                    bc+=weight*pixel[2];
                }
            }
        }
        auto rounded=[](double s){return uint8_t(std::clamp(std::floor(s+.5),0.,255.));};
        if(im.format==rec::Format::BGR)std::swap(r,bc);
        auto rgb=out.pixels.data()+dst*3;
        rgb[0]=rounded(r);
        rgb[1]=gray?rgb[0]:rounded(gc);
        rgb[2]=gray?rgb[0]:rounded(bc);
    }
    return out;
}
}
