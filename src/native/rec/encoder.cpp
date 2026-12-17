#include <array>
#include "tile.h"
#include "encoder.h"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace lw::rec {
Encoder::Encoder(const Weights& weights,CpuPolicy policy,CpuPool* scheduler):cpu(policy),pool(scheduler) {
    auto info=weights.inventory();
    for(const auto& [key,t]:info.at("tensors").items()) {
        if(key.find("model.encoder.pope.")==0) continue;
        auto view=weights.require(key);
        auto values=view.copy_f32();
        if(cpu.packed() && key!="model.decoder.embedding.weight" && (view.shape.size()==2 || key.find(".downsample.conv.weight")!=std::string::npos)){
            int out=int(view.shape[0]),in=int(values.size()/out);
            int padded=(out+7)&~7;
            Vec packed(padded*in);
            for(int o=0;o<out;o++)for(int i=0;i<in;i++)
                packed[o/8*8*in+i*8+o%8]=values[o*in+i];
            values.swap(packed);
        }
        if(cpu.avx2() && key.find(".dwconv.weight")!=std::string::npos
           && view.shape.size()==4 && view.shape[0]%32==0 && values.size()==49*view.shape[0]){
            size_t c=values.size()/49;
            Vec taps(values.size());
            for(size_t k=0;k<c;k++)for(size_t i=0;i<49;i++)taps[i*c+k]=values[k*49+i];
            values.swap(taps);
        }
        params.emplace(key,std::move(values));
    }
}

// Each token is contiguous. Accumulate each output in input-channel order.
Vec Encoder::linear(const Vec& x,const std::string& name,int in,int out,bool bias,Vec y) const {
    LW_SCOPE("linear",name.c_str(),int(x.size()/in),in,out);
    const auto& weights=param(name+".weight");
    const auto* b=bias ? param(name+".bias").data() : nullptr;
    if(cpu.packed())return project(x,name,in,out,b,std::move(y));
    if(x.size()%in || weights.size()!=size_t(in)*out) throw std::logic_error("linear dimensions");
    int rows=int(x.size()/in);
    y.resize(size_t(rows)*out);
    for(int o=0;o<out;++o) {
        const float* a=weights.data()+o*in;
        for(int i=0;i<rows;++i) {
            const float* p=x.data()+i*in;
            float sum=0;
            for(int k=0;k<in;++k) sum+=p[k]*a[k];
            y[i*out+o]=sum+(b?b[o]:0.f);
        }
    }
    return y;
}

// Pass dimensions and buffers by value. The tile loop must not reload captured
// vector metadata every time an out-of-line SIMD kernel writes its output.
static void project_block(CpuPolicy cpu,const float* x,const float* weights,float* y,
                          size_t rows,int in,int out,int n,const float* b) {
#if defined(_M_X64) || defined(__x86_64__)
    if(cpu.avx2() && n==out && n%16==0 && rows>=48 && in*n>=131072){
        avx_project_slice(x,weights,y,int(rows),in,in,0,n);
        if(b)for(size_t i=0;i<rows;i++)for(int j=0;j<out;j++)y[i*out+j]+=b[j];
        return;
    }
    // CTC projection: finish all tokens while a 128 KiB weight panel
    // is hot. Only the final panel contains padded vocabulary entries.
    if(cpu.avx2() && n>=4096 && in==256){
        LW_SCOPE("ctc.panels");
        constexpr int panel=128;
        alignas(32) float tile[8*panel];
        for(int j=0;j<n;j+=panel){
            const int width=std::min(panel,n-j), valid=std::min(width,out-j);
            for(size_t i=0;i<rows;){
                const int block=rows-i>=8?8:4;
                avx_rows(x+i*in,weights+j*in,tile,in,width,block);
                for(int r=0;r<block;r++){
                    auto dst=y+(i+r)*out+j;
                    auto src=tile+r*width;
                    for(int d=0;d<valid;d++)dst[d]=src[d]+(b?b[j+d]:0.f);
                }
                i+=block;
            }
        }
        return;
    }
#endif
    thread_local Vec tail;
    if(n!=out)tail.resize(8*n);
    for(size_t i=0;i<rows;){
        int block=4;
        float* dst=n==out?y+i*out:tail.data();
#if defined(_M_X64) || defined(__x86_64__)
        if(cpu.avx2() && n%16==0 && i<rows/12*12){
            block=6;
            avx_sixteen(x+i*in,weights,dst,in,n);
        }else if(cpu.avx2() && rows-i>=8){
            block=8;
            avx_rows(x+i*in,weights,dst,in,n,8);
        }else
#endif
        dot4(cpu,x+i*in,weights,dst,in,n);
        if(b || n!=out)for(int r=0;r<block;r++)for(int j=0;j<out;j++)
            y[(i+r)*out+j]=dst[r*n+j]+(b?b[j]:0.f);
        i+=block;
    }
}

Vec Encoder::project(const Vec& x,const std::string& name,int in,int out,const float* b,Vec y) const {
    const auto& weights=param(name+".weight");
    int n=(out+7)&~7;
    if(x.size()%(4*in) || weights.size()!=size_t(in)*n)throw std::logic_error("tile dimensions "+name);
    size_t rows=x.size()/in;
    y.resize(rows*out);
    auto project_rows=[&](size_t begin,size_t end){
        project_block(cpu,x.data()+begin*in,weights.data(),y.data()+begin*out,end-begin,in,out,n,b);
    };
    // Keep 6-row pairs intact. Only the final partition handles the 4/8-row tail.
    if(pool && pool->available() && rows>=24 && rows*in*n>=2000000){
        const size_t groups=rows/12;
        pool->run(int(groups),[&](int lane,int lanes){
            project_rows(groups*lane/lanes*12,lane+1==lanes?rows:groups*(lane+1)/lanes*12);
        });
    }else project_rows(0,rows);
    return y;
}

void Encoder::norm(Vec& x,const std::string& name,int c,bool center) const {
    LW_SCOPE("norm",name.c_str());
    const auto& scale=param(name+".weight");
    const float* bias=center?param(name+".bias").data():nullptr;
    for(size_t i=0;i<x.size();i+=c) {
        float* p=x.data()+i;
        double mean=center?std::accumulate(p,p+c,0.0)/c:0;
        double sq=0;
        for(int j=0;j<c;++j) sq+=(p[j]-mean)*(p[j]-mean);
        float inv=1.f/std::sqrt(float(sq/c)+1e-6f);
        for(int j=0;j<c;++j) p[j]=(p[j]-float(mean))*inv*scale[j]+(bias?bias[j]:0.f);
    }
}

static void residual(Vec& x,const Vec& y) {
    for(size_t i=0;i<x.size();++i) x[i]+=y[i];
}

#if defined(LWOCR_STREAM_FFN) && (defined(_M_X64) || defined(__x86_64__))
// Tile both token and hidden dimensions. Every reduction consumes hidden
// channels in increasing order. Scratch never grows with the line width.
void Encoder::feed_forward(Vec& x,const Vec& z,const std::string& name,int c,int hidden,
                           bool gated) const {
    const int rows=int(x.size()/c);
    LW_SCOPE("rec.ffn",name.c_str(),rows,c,hidden);
    const float* up=param(name+(gated?".mlp.w1.weight":".pw1.weight")).data();
    const float* other=gated?param(name+".mlp.w3.weight").data():nullptr;
    const float* down=param(name+(gated?".mlp.w2.weight":".pw2.weight")).data();
    const float* b1=gated?nullptr:param(name+".pw1.bias").data();
    const float* b2=gated?nullptr:param(name+".pw2.bias").data();
    constexpr int strip=48,panel=128;
    const int tasks=(rows+strip-1)/strip;
    auto run=[&](int lane,int lanes){
        thread_local Vec scratch;
        scratch.resize(strip*(2*panel+c));
        float* gate=scratch.data();
        float* val=gate+strip*panel;
        float* sum=val+strip*panel;
        for(int task=lane;task<tasks;task+=lanes){
            int first=task*strip,m=std::min(rows-first,strip);
            const float* src=z.data()+first*c;
            for(int j=0;j<hidden;j+=panel){
                avx_project_slice(src,up+j*c,gate,m,c,c,0,panel);
                if(gated){
                    avx_project_slice(src,other+j*c,val,m,c,c,0,panel);
                    avx_swiglu(gate,val,m*panel);
                }else{
                    for(int i=0;i<m;i++)for(int k=0;k<panel;k++){
                        float v=gate[i*panel+k]+b1[j+k];
                        gate[i*panel+k]=0.5f*v*(1.f+std::erf(v*0.7071067811865475f));
                    }
                }
                avx_project_slice(gate,down,sum,m,panel,hidden,j,c);
            }
            auto dst=x.data()+first*c;
            if(b2)for(int i=0;i<m;i++)for(int k=0;k<c;k++)sum[i*c+k]+=b2[k];
            for(int i=0;i<m*c;i++)dst[i]+=sum[i];
        }
    };
    if(pool && pool->available())pool->run(tasks,run);
    else run(0,1);
}
#endif

void Encoder::local(Vec& x,const std::string& name,int h,int w,int c,WorkerScratch& tmp) const {
    auto& z=tmp.z;
    z.resize(x.size());
    {
        LW_SCOPE("depthwise",name.c_str());
        const auto& a=param(name+".dwconv.weight");
        const auto& b=param(name+".dwconv.bias");
#if defined(_M_X64) || defined(__x86_64__)
        if(cpu.avx2() && c%32==0){
            for(size_t base=0;base<x.size();base+=h*w*c)
                avx_local(x.data()+base,a.data(),b.data(),z.data()+base,h,w,c);
        }
        else
#endif
        for(int y=0;y<h;++y) for(int j=0;j<w;++j) for(int k=0;k<c;++k) {
            float sum=0;
            for(int dy=std::max(-3,-y);dy<=std::min(3,h-y-1);++dy)
                for(int dx=std::max(-3,-j);dx<=std::min(3,w-j-1);++dx)
                    sum+=x[((y+dy)*w+j+dx)*c+k]*a[k*49+(dy+3)*7+dx+3];
            z[(y*w+j)*c+k]=sum+b[k];
        }
    }
    norm(z,name+".norm",c,true);
#if defined(LWOCR_STREAM_FFN) && (defined(_M_X64) || defined(__x86_64__))
    if(cpu.avx2())return feed_forward(x,z,name,c,c*4,false);
#endif
    auto& expanded=tmp.gate;
    expanded=linear(z,name+".pw1",c,c*4,true,std::move(expanded));
    {
        LW_SCOPE("gelu");
        for(float& v:expanded) v=0.5f*v*(1.f+std::erf(v*0.7071067811865475f));
    }
    z=linear(expanded,name+".pw2",c*4,c,true,std::move(z));
    residual(x,z);
}

Vec Encoder::down(const Vec& x,const std::string& name,int h,int w,int c,int stride) const {
    LW_SCOPE("down",name.c_str());
    const auto& a=param(name+".conv.weight");
    const auto& b=param(name+".conv.bias");
    int oc=c+128;
    const int images=int(x.size()/(h*w*c));
    Vec z(images*(h/stride)*w*oc);
#if defined(_M_X64) || defined(__x86_64__)
    if(cpu.avx2()){
        // The two downsample layers have 1152/2304 inputs per row.
        // Gather in the original channel-major order, retaining one strip.
        constexpr int strip=24;
        Vec patch(strip*c*9);
        for(int image=0;image<images;image++)
        for(int base=0;base<h/stride*w;base+=strip){
            int count=std::min(strip,h/stride*w-base);
            for(int i=0;i<count;i++){
                const int y=(base+i)/w*stride,j=(base+i)%w;
                float* dst=patch.data()+i*c*9;
                for(int t=0;t<9;t++){
                    int r=y+t/3-1,col=j+t%3-1;
                    if(r<0 || r>=h || col<0 || col>=w){
                        for(int k=0;k<c;k++)dst[k*9+t]=0;
                    }else{
                        auto src=x.data()+((image*h+r)*w+col)*c;
                        for(int k=0;k<c;k++)dst[k*9+t]=src[k];
                    }
                }
            }
            auto dst=z.data()+(image*(h/stride)*w+base)*oc;
            avx_project_slice(patch.data(),a.data(),dst,count,c*9,c*9,0,oc);
            for(int i=0;i<count;i++)for(int k=0;k<oc;k++)dst[i*oc+k]+=b[k];
        }
        norm(z,name+".norm",oc);
        return z;
    }
#endif
    // Gather the 3x3 neighborhood in OIHW order for contiguous dot products.
    Vec patch((cpu.packed()?4:1)*c*9);
    for(int y=0;y<h;y+=stride) for(int j=0;j<w;++j) {
        int row=y/stride*w+j;
        int slot=cpu.packed()?row%4:0;
        for(int k=0;k<c;++k) for(int t=0;t<9;++t) {
            int r=y+t/3-1, col=j+t%3-1;
            patch[slot*c*9+k*9+t]=(r<0||r>=h||col<0||col>=w)?0:x[(r*w+col)*c+k];
        }
        if(cpu.packed()){
            if(slot==3){
                auto dst=z.data()+(row-3)*oc;
                dot4(cpu,patch.data(),a.data(),dst,c*9,oc);
                for(int i=0;i<4*oc;i++)dst[i]+=b[i%oc];
            }
            continue;
        }
        for(int o=0;o<oc;++o) {
            float sum=0;
            for(int k=0;k<c*9;++k) sum+=patch[k]*a[o*c*9+k];
            z[(y/stride*w+j)*oc+o]=sum+b[o];
        }
    }
    norm(z,name+".norm",oc);
    return z;
}

// One probability row at a time, no N by N workspace.
void Encoder::global(Vec& x,const std::string& name,int h,int w,int c,WorkerScratch& tmp) const {
    int n=h*w;
    const int tokens=int(x.size()/c);
    auto& z=tmp.z;
    z=x;
    norm(z,name+".norm1",c);
    auto& qkv=tmp.qkv;
    qkv=linear(z,name+".qkv",c,3*c,true,std::move(qkv));
    {
        LW_SCOPE("rope");
        // All official shapes fit 160 positions on each axis. The frequencies
        // repeat across heads and blocks. Keep the scalar path as an oracle.
        struct Rotation {float cs,sn;};
        static const auto rotations=[]{
            std::array<Rotation,160*8> table;
            for(int pos=0;pos<160;++pos)for(int d=0;d<8;++d){
                float angle=float(pos)/std::pow(10000.f,float(d)/8);
                table[pos*8+d]={std::cos(angle),std::sin(angle)};
            }
            return table;
        }();
        for(int i=0;i<tokens;++i) for(int pair=0;pair<16;++pair) {
            int pos=pair<8?(i%n)/w:i%w;
            float cs,sn;
            if(cpu.packed() && pos<160){
                auto rot=rotations[pos*8+pair%8];
                cs=rot.cs;
                sn=rot.sn;
            }else{
                float angle=float(pos)/std::pow(10000.f,float(pair%8)/8);
                cs=std::cos(angle);
                sn=std::sin(angle);
            }
            for(int j=0;j<2*c;j+=32) {
                float* p=qkv.data()+i*3*c+j+pair*2;
                float u=p[0],v=p[1];
                p[0]=u*cs-v*sn;
                p[1]=u*sn+v*cs;
            }
        }
    }
    {
        LW_SCOPE("attention",name.c_str(),n,32,c);
        // Projections share the flattened token dimension. The attention
        // matrix and both spatial axes restart at each image boundary.
        for(int start=0;start<tokens;start+=n){
        const float* qbase=qkv.data()+start*3*c;
        float* output=z.data()+start*c;
#if defined(_M_X64) || defined(__x86_64__)
        if(cpu.avx2() && n>=8){
            auto heads=[&](int lane,int lanes){
                // Pack a single head, then reuse it across all query blocks.
                thread_local Vec scratch;
                scratch.resize(72*n);
                float* keys=scratch.data();
                float* values=keys+32*n;
                float* dots=values+32*n;
                for(int head=32*lane;head<c;head+=32*lanes){
                    for(int j=0;j<n;j++){
                        auto k=qbase+j*3*c+c+head;
                        std::copy_n(k,32,keys+j*32);
                        std::copy_n(k+c,32,values+j*32);
                    }
                    // The 40x112 ladder step has 140 final tokens. Slide
                    // the last query block back inside this image, repeating
                    // at most seven queries without padding the softmax keys.
                    for(int first=0;first<n;first+=8){
                        int i=std::min(first,n-8);
                        {
                            LW_SCOPE("attention.qk");
                            avx_qk8(qbase+i*3*c+head,3*c,keys,dots,n);
                        }
                        avx_attention8(dots,values,output+i*c+head,n,c);
                    }
                }
            };
            if(pool && pool->available() && n>=128)pool->run(c/32,heads);
            else heads(0,1);
        }else
#endif
        {
        Vec scores(n);
        for(int i=0;i<n;++i) for(int head=0;head<c;head+=32) {
            auto q=qbase+i*3*c+head;
            for(int j=0;j<n;++j) {
                auto k=qbase+j*3*c+c+head;
                float dot=0;
                for(int d=0;d<32;++d) dot+=q[d]*k[d];
                scores[j]=dot/std::sqrt(32.f);
            }
            float peak=*std::max_element(scores.begin(),scores.end());
            double total=0;
            for(float& v:scores) total+=(v=std::exp(v-peak));
            float* dst=output+i*c+head;
            std::fill_n(dst,32,0.f);
            for(int j=0;j<n;++j) {
                auto v=qbase+j*3*c+2*c+head;
                float prob=float(scores[j]/total);
                for(int d=0;d<32;++d) dst[d]+=prob*v[d];
            }
        }
        }
        }
    }
    tmp.output=linear(z,name+".proj",c,c,true,std::move(tmp.output));
    residual(x,tmp.output);
    z=x;
    norm(z,name+".norm2",c);
    int hidden=c==256?640:1024;
#if defined(LWOCR_STREAM_FFN) && (defined(_M_X64) || defined(__x86_64__))
    if(cpu.avx2())return feed_forward(x,z,name,c,hidden,true);
#endif
    auto& gate=tmp.gate;
    gate=linear(z,name+".mlp.w1",c,hidden,false,std::move(gate));
    auto& value=tmp.value;
    value=linear(z,name+".mlp.w3",c,hidden,false,std::move(value));
    {
        LW_SCOPE("swiglu");
#if defined(_M_X64) || defined(__x86_64__)
        if(cpu.avx2())avx_swiglu(gate.data(),value.data(),int(gate.size()));
        else
#endif
        for(size_t i=0;i<gate.size();++i)
            gate[i]=gate[i]/(1.f+std::exp(-gate[i]))*value[i];
    }
    z=linear(gate,name+".mlp.w2",hidden,c,false,std::move(z));
    residual(x,z);
}

Vec Encoder::forward(const Vec& input,int h,int w,const Trace& trace,std::chrono::steady_clock::time_point* head_start,bool visual,int batch) const {
    if(batch!=1 && (batch!=2 || !cpu.avx2() || visual || trace))
        throw std::invalid_argument("invalid CTC micro batch");
    if(h<2||h>16||h%2||w<1||w>160||input.size()!=size_t(batch*h*w*128))
        throw std::invalid_argument("invalid stem shape");
    int c=128;
    WorkerScratch tmp;
    Vec x(input.size());
    for(int image=0;image<batch;image++)for(int i=0;i<h*w;++i)for(int j=0;j<c;++j)
        x[(image*h*w+i)*c+j]=input[(image*c+j)*h*w+i];
    auto dump=[&](const std::string& key) {
        if(!trace) return;
        Vec nchw(x.size());
        for(int i=0;i<h*w;++i) for(int j=0;j<c;++j) nchw[j*h*w+i]=x[i*c+j];
        trace(key,nchw);
    };
    for(int s=0;s<3;++s) {
        auto stage="encoder.stages."+std::to_string(s);
        LW_SCOPE("stage",stage.c_str());
        for(int b=0;b<6;++b) {
            auto block=stage+".blocks."+std::to_string(b);
            if(s==0 || (s==1 && b<2)) local(x,block,h,w,c,tmp);
            else global(x,block,h,w,c,tmp);
            if(s==0 && b==0) dump("local");
            if(s==1 && b==2) dump("attention");
        }
        if(s<2) {
            x=down(x,stage+".downsample",h,w,c,s+1);
            h/=s+1;
            c+=128;
        }
        dump("stage"+std::to_string(s));
    }
    if(head_start) *head_start=std::chrono::steady_clock::now();
    if(visual)return x;
    LW_SCOPE("ctc");
    Vec pooled(batch*w*c);
    for(int image=0;image<batch;image++)for(int i=0;i<w*c;++i) {
        auto& value=pooled[image*w*c+i];
        for(int j=0;j<h;++j) value+=x[(image*h+j)*w*c+i];
        value/=h;
    }
    auto head=linear(pooled,"encoder.last_stage_layer.last_conv",384,256,false);
    for(auto& v:head) v=v*std::clamp(v+3.f,0.f,6.f)/6.f;
    if(trace) trace("head",head);
    return linear(head,"decoder.fc",256,19685);
}
}
