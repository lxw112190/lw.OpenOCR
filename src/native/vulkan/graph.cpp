#include "graph.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>

namespace lw::gpu {
namespace {
using S=std::string;
struct Slice { U offset,length; };
struct Tensor {
    U h=0,w=0,c=0;
    std::shared_ptr<Slice> storage;
    // Nonzero pitch denotes a channel view inside a live DET aggregation.
    U channel=0,pitch=0;
    U addr()const{return storage->offset+channel;}
    U size()const{return h*w*c;}
};
struct Param {U offset;std::vector<size_t> shape;bool token=false;};
using Table=std::unordered_map<S,Param>;
constexpr U MiB=1024*1024/sizeof(float);
void require(bool ok,const S& msg){if(!ok)throw Error("GPU graph: "+msg);}

// The loader has already checked every tensor against the official schema.
// Convert OIHW to (tap,input) x output once, including depthwise tap-major.
void pack(const Weights& weights,Table& params,V& blob){
    auto inv=weights.inventory();
    for(auto& [key,info]:inv.at("tensors").items()){
        auto t=weights.require(key);
        if(!t.f32 || key.find("model.")!=0)continue;
        S name=key.substr(6);
        auto values=t.copy_f32();
        auto shape=t.shape;
        blob.resize((blob.size()+3)&~size_t(3));
        U base=U(blob.size());
        bool alignOutput=name=="decoder.fc.weight" || name=="decoder.fc.bias" ||
                         name.find(".dcn.conv_offset.")!=S::npos;
        if(alignOutput)
            require(shape[0]==(name.find("decoder.fc.")==0?19685u:54u),"projection output channels");
        params.emplace(name,Param{base,shape});
        if((shape.size()==2 || shape.size()==4) && name!="decoder.embedding.weight"){
            size_t n=shape[0],ic=shape[1],taps=values.size()/n/ic;
            // AR token projections load one tile of 16 columns per workgroup.
            // Cross-attention KV is a full visual projection, not a token step.
            if(name=="decoder.tgt_word_prj.weight" ||
               (name.rfind("decoder.decoder.",0)==0 && name.find(".cross_attn.kv.")==S::npos)){
                require(taps==1 && ic%8==0,"AR projection shape");
                blob.resize(base+((n+15)&~size_t(15))*ic);
                for(size_t o=0;o<n;o++)for(size_t i=0;i<ic;i++)
                    blob[base+((o/16)*ic+i)*16+o%16]=values[o*ic+i];
                params.at(name).token=true;
                continue;
            }
            // Align the DCN offsets and CTC logits for the vector projection.
            // Only the physical row stride changes, never the class count.
            size_t pitch=alignOutput?((n+3)&~size_t(3)):n;
            blob.resize(base+pitch*ic*taps);
            for(size_t o=0;o<n;o++)for(size_t i=0;i<ic;i++)for(size_t k=0;k<taps;k++)
                blob[base+(k*ic+i)*pitch+o]=values[(o*ic+i)*taps+k];
            params.at(name).shape[0]=pitch;
        }else{
            if(name.size()>12 && name.substr(name.size()-12)==".running_var")
                for(auto& v:values)v=1.f/std::sqrt(v+1e-5f);
            blob.insert(blob.end(),values.begin(),values.end());
            if(alignOutput)blob.resize((blob.size()+3)&~size_t(3));
        }
    }
    for(auto& [key,t]:params){
        if(key.size()<=12 || key.substr(key.size()-12)!=".running_var")continue;
        U scale=params.at(key.substr(0,key.size()-12)+".weight").offset;
        for(size_t i=0;i<t.shape[0];i++)blob[scale+i]*=blob[t.offset+i];
    }
}

// These three filters share a 3x3, 32-input patch. Pack their output channels
// in the same order expected by the polygon/score readback.
void pack_detection_head(Table& params,V& blob){
    constexpr U depth=9*32;
    U start=(U(blob.size())+3)&~3u;
    U bias=start+depth*16;
    blob.resize(bias+16);
    U cursor=0;
    for(S name:{"cls_dense","cls_sparse","reg_sparse"}){
        S key="bbox_head.out_conv_"+name;
        auto& w=params.at(key+".weight");
        auto& b=params.at(key+".bias");
        U count=cursor<2?1:14;
        require(w.shape==std::vector<size_t>{count,32,3,3} &&
                b.shape==std::vector<size_t>{count},"detection head shape");
        for(U j=0;j<count;j++){
            blob[bias+cursor+j]=blob[b.offset+j];
            for(U k=0;k<depth;k++)blob[start+16*k+cursor+j]=blob[w.offset+count*k+j];
        }
        cursor+=count;
    }
    params.emplace("det_head.weight",Param{start,{16,32,3,3}});
    params.emplace("det_head.bias",Param{bias,{16}});
}
}

struct Graph::Impl {
    Table det,rec;
    Table* params=nullptr;
    std::unique_ptr<Device> gpu;
    U start;
    U batch=1;
    std::map<U,std::weak_ptr<Slice>> live;
    Impl(int index,uint64_t budget,const Weights* detector,const Weights* recognizer){
        V packed(1); // offset zero means no bias
        if(detector){
            pack(*detector,det,packed);
            pack_detection_head(det,packed);
        }
        if(recognizer)pack(*recognizer,rec,packed);
        start=(U(packed.size())+3)&~3u;
        U workspace=detector?512*MiB:32*MiB;
        if(budget && budget<4ull*workspace)workspace=U(budget/4);
        if(workspace<(detector?1600*1600*3:64*640*3))throw Error("Vulkan workspace limit too small");
        gpu=std::make_unique<Device>(index,start+workspace);
        gpu->upload(0,packed);
    }
    // First fit among still-live tensors. Compute barriers also order reuse after reads.
    Tensor alloc(U h,U w,U c){
        uint64_t need=(uint64_t(h)*w*c+3)&~uint64_t(3);
        U off=start;
        for(auto it=live.begin();it!=live.end();){
            if(auto span=it->second.lock()){
                if(span->offset-off>=need)break;
                off=span->offset+span->length;
                ++it;
            }else it=live.erase(it);
        }
        require(need && need<=gpu->capacity-off,"workspace limit exceeded");
        auto span=std::make_shared<Slice>(Slice{off,U(need)});
        live[off]=span;
        return {h,w,c,span};
    }
    U at(const S& key){return params->at(key).offset;}
    Tensor input(const V& data,U h,U w,Table& table,U lines=1){
        batch=lines;
        params=&table;
        auto t=alloc(h,w,3);
        require(t.size()==data.size(),"input size");
        gpu->beginInput(t.addr(),data.data(),data.size());
        return t;
    }
    void flat(Kernel k,U n,std::initializer_list<U> args){
        U groups=(n+127)/128;
        gpu->run(k,std::min(groups,32768u),(groups+32767)/32768,args);
    }
    Tensor product(const Tensor& x,const S& key,bool bias=false,U sy=1,U sx=1,
                   const Tensor* target=nullptr,U op=0,const S& bnKey={}){
        const auto& weight=params->at(key+".weight");
        auto& s=weight.shape;
        U n=U(s.at(0)),ic=U(s.at(1)),k=s.size()==4?U(s[2]):1;
        U b=bias?at(key+".bias"):0;
        // Wide owns each destination vector once. Residual and SwiGLU
        // read the previous vector before overwriting it, never the input.
        bool wide=ic%16==0 && n%4==0 && n>=16;
        if(op==7)require(wide && n==3*ic && ic%32==0 && k==1 && !target &&
                         bias && batch && x.h%batch==0,"encoder QKV shape");
        if(op==8)require(wide && n==2*ic && ic==384 && k==1 && !target &&
                         !bias && batch && x.h%batch==0,"decoder KV shape");
        bool vector=weight.token;
        if(vector)require(x.h==1 && x.w<=2 && !b && k==1 && bnKey.empty(),"token projection");
        if(x.pitch || (target && target->pitch))
            require(params==&det && (wide || ic==1) && !bnKey.empty() && sx==1 && sy==1,
                    "strided block");
        if(target)require((wide || vector || (ic==1 && target->pitch)) &&
                          target->c==n && target->h==x.h/sy && target->w==x.w/sx
                          && target->addr()!=x.addr(),"in-place projection");
        // A depthwise layer needs dense scratch until BN writes the slice.
        auto y=target && (wide || vector)?*target:alloc(x.h/sy,x.w/sx,n);
        if(ic==1 && k>1){
            require(n==x.c && sx==sy && !x.pitch,key);
            require(n%4==0,"depthwise alignment");
            // Keep DET on the original reduction. Vectorized rounding can move
            // a crop boundary enough to fail CTC score parity on Radeon.
            if(params==&det){
                // Reuse adjacent windows only along the spatial axis.
                U stripe=(k==5 && sx==1 && x.w%4==0)?4:1;
                flat(Spatial,y.size()/stripe,{1,x.addr(),y.addr(),y.size()/stripe,x.h,x.w,n,y.w,k,sx,weight.offset,b,stripe});
            }
            else
                for(U i=0;i<batch;i++)
                    flat(Depthwise,y.size()/batch/4,{1,x.addr()+i*(x.size()/batch),y.addr()+i*(y.size()/batch),
                         y.size()/batch/4,x.h/batch,x.w,n,y.w,k,sx,weight.offset,b});
        }else{
            require(ic==x.c && (k!=1 || (sx==1 && sy==1)),key);
            // Spatial convolutions need independent padding. Linear projections
            // consume the stacked rows together in one matrix multiplication.
            U parts=k==1?1:batch;
            U rows=y.h*y.w/parts;
            if(vector){
                gpu->run(x.w==1?Vector:VectorPair,(n+15)/16,1,{x.addr(),weight.offset,y.addr(),x.w,n,ic,op});
                return y;
            }else if(wide){
                U mean=0,scale=0,shift=0;
                if(!bnKey.empty()){
                    mean=at(bnKey+".running_mean");
                    scale=at(bnKey+".weight");
                    shift=at(bnKey+".bias");
                }
                bool narrow=n<=32;
                U tile=narrow?32:64;
                for(U i=0;i<parts;i++)
                    gpu->run((op==7 || op==8)?Qkv:(narrow?Narrow:Wide),(n+tile-1)/tile,(rows+tile-1)/tile,
                         {x.addr()+i*(x.size()/parts),weight.offset,y.addr()+i*(y.size()/parts),
                          rows,n,ic*k*k,k,ic,x.w,x.h/parts,y.w,sx,sy,b,
                          op,mean,scale,shift,x.pitch,y.pitch,x.h*x.w/batch});
                return y;
            }
            else
                for(U i=0;i<parts;i++)
                    gpu->run(Gemm,(n+31)/32,(rows+31)/32,
                         {x.addr()+i*(x.size()/parts),weight.offset,y.addr()+i*(y.size()/parts),
                          rows,n,ic*k*k,k,ic,x.w,x.h/parts,y.w,sx,sy,b});
        }
        if(!bnKey.empty())return bn(y,bnKey,op,target);
        require(!op,"unsupported projection epilogue");
        return y;
    }
    Tensor bn(const Tensor& x,const S& key,U activation,const Tensor* target=nullptr){
        auto y=target?*target:x;
        flat(Point,x.size(),{5,x.addr(),y.addr(),x.size(),x.c,at(key+".running_mean"),
                            at(key+".weight"),at(key+".bias"),activation,y.pitch});
        return y;
    }
    Tensor norm(const Tensor& x,const S& key,bool center=false){
        auto y=alloc(x.h,x.w,x.c);
        gpu->run(Normalize,x.h*x.w,1,{x.addr(),y.addr(),x.c,at(key+".weight"),center?at(key+".bias"):0u});
        return y;
    }
    Tensor unary(Tensor x,U op){
        flat(Point,x.size(),{op,x.addr(),x.addr(),x.size(),x.c});
        return x;
    }
    Tensor decoderAttention(const Tensor& q,U kv,U n,U stride){
        constexpr U dim=384;
        require(q.h==1 && q.w<=2 && n<=1280 && (q.c==dim || q.c==3*dim),"decoder attention");
        auto y=alloc(1,q.w,dim);
        gpu->run(Attention,q.w,dim/32,{q.addr(),kv,y.addr(),dim,n,2*dim,q.c,stride});
        return y;
    }
    Tensor encoderAttention(const Tensor& q){
        U c=q.c/3,n=q.h*q.w/batch;
        require(n && n<=1280 && c && c%32==0 && n%4==0 && q.h%batch==0,"encoder attention");
        auto y=alloc(q.h,q.w,c);
        // In a page engine the DET workspace is idle during recognition.
        // Fit more query rows in that space without growing the device heap.
        // Small workspaces keep the original per-batch scratch limit.
        U heads=c/32,chunk=256/batch;
        if(gpu->capacity-start>=128*MiB){
            U rows=16*MiB/(batch*heads*n);
            chunk=std::max(chunk,rows/32*32);
        }
        auto scratch=alloc(batch*heads,std::min(n,chunk),n);
        for(U base=0;base<n;base+=chunk){
            U rows=std::min(n-base,chunk),groups=batch*heads*((rows+31)/32);
            gpu->run(Tile,(n+31)/32,groups,{q.addr(),scratch.addr(),y.addr(),n,c,rows,base,0});
            gpu->run(Softmax,batch*rows*heads,1,{scratch.addr(),n});
            gpu->run(Tile,1,groups,{q.addr(),scratch.addr(),y.addr(),n,c,rows,base,1});
        }
        return y;
    }
    void mlp(const Tensor& x,const Tensor& z,const S& p){
        auto g=product(z,p+"w1");
        product(z,p+"w3",false,1,1,&g,4);
        product(g,p+"w2",false,1,1,&x,1);
    }
    Tensor encode(Tensor x){
        for(int i=0;i<2;i++){
            S p="encoder.pope."+std::to_string(i)+".";
            x=bn(product(x,p+"conv",false,2,2),p+"norm",2);
        }
        for(int s=0;s<3;s++){
            S stage="encoder.stages."+std::to_string(s);
            for(int b=0;b<6;b++){
                S p=stage+".blocks."+std::to_string(b)+".";
                if(!s || (s==1 && b<2)){
                    auto z=norm(product(x,p+"dwconv",true),p+"norm",true);
                    z=unary(product(z,p+"pw1",true),2);
                    product(z,p+"pw2",true,1,1,&x,1);
                }else{
                    auto qkv=product(norm(x,p+"norm1"),p+"qkv",true,1,1,nullptr,7);
                    auto z=encoderAttention(qkv);
                    product(z,p+"proj",true,1,1,&x,1);
                    mlp(x,norm(x,p+"norm2"),p+"mlp.");
                }
            }
            if(s<2){
                S p=stage+".downsample.";
                x=norm(product(x,p+"conv",true,U(s+1)),p+"norm");
            }
        }
        return x;
    }
    static constexpr U classes=19685;
    void selectTop(const Tensor& logits,U dst){
        require(logits.h==1 && (logits.c==classes || logits.c==((classes+3)&~3u)),"greedy head");
        gpu->run(Top,logits.w,1,{logits.addr(),dst,classes,logits.c});
    }
    static void checkPair(float id,float score){
        require(id>=0 && id<classes && score>0 && score<=1,"nonfinite head output");
    }
    V ctc(const Tensor& x){
        auto pooled=alloc(1,x.w*batch,x.c);
        U span=x.w*x.c;
        for(U i=0;i<batch;i++)
            flat(Point,span,{8,x.addr()+i*(x.size()/batch),pooled.addr()+i*span,span,x.c,x.h/batch});
        auto head=unary(product(pooled,"encoder.last_stage_layer.last_conv"),3);
        auto logits=product(head,"decoder.fc",true);
        auto pairs=alloc(1,logits.w,2);
        selectTop(logits,pairs.addr());
        auto out=gpu->read(pairs.addr(),2*logits.w);
        for(size_t i=0;i<out.size();i+=2)checkPair(out[i],out[i+1]);
        return out;
    }
    void generate(const Tensor& visual,rec::Encoder::Generation* results){
        constexpr U dim=384,limit=200,chunk=4,historyStride=limit*2*dim;
        const U tokens=visual.h*visual.w/batch,visualStride=tokens*2*dim;
        Tensor kv[2],history[2];
        S prefix[]={"decoder.decoder.0.","decoder.decoder.1."};
        for(int i=0;i<2;i++){
            kv[i]=product(visual,prefix[i]+"cross_attn.kv",false,1,1,nullptr,8);
            history[i]=alloc(batch,limit,dim*2);
        }
        // Read back four steps at a time and discard each suffix after EOS.
        // Each line owns its KV cache. Only active rows share projection weights.
        // Keep the original cache index when row zero finishes before row one.
        auto pairs=alloc(batch,chunk,2);
        U active=batch,first=0,embedding=at("decoder.embedding.weight");
        U token[2]={classes,classes};
        for(U step=0;step<limit;step++){
            U slot=step%chunk;
            if(step && !slot)gpu->begin();
            auto x=alloc(1,active,dim);
            U previous=slot?pairs.addr()+2*active*(slot-1):0;
            flat(Point,x.size(),{10,embedding,x.addr(),x.size(),dim,previous,token[first],token[1]});
            for(int i=0;i<2;i++){
                const S& p=prefix[i];
                auto qkv=product(norm(x,p+"norm1"),p+"self_attn.qkv");
                U cache=history[i].addr()+first*historyStride;
                // Rotate Q in place and write rotated K and raw V directly to history.
                flat(Point,active*dim,{7,qkv.addr(),cache+step*2*dim,active*dim,dim,historyStride,step});
                auto self=decoderAttention(qkv,cache,step+1,historyStride);
                product(self,p+"self_attn.out_proj",false,1,1,&x,1);
                auto q=product(norm(x,p+"norm2"),p+"cross_attn.q");
                auto cross=decoderAttention(q,kv[i].addr()+first*visualStride,tokens,visualStride);
                product(cross,p+"cross_attn.out_proj",false,1,1,&x,1);
                mlp(x,norm(x,p+"norm3"),p+"ffn.");
            }
            auto logits=product(norm(x,"decoder.norm_out"),"decoder.tgt_word_prj");
            selectTop(logits,pairs.addr()+2*active*slot);
            if(slot+1==chunk || step+1==limit){
                auto values=gpu->read(pairs.addr(),2*active*(slot+1));
                for(U r=0;r<active;r++){
                    auto& result=results[first+r];
                    for(U j=0;j<=slot;j++){
                        U pos=2*(j*active+r);
                        checkPair(values[pos],values[pos+1]);
                        token[first+r]=U(values[pos]);
                        result.ids.push_back(token[first+r]);
                        result.probabilities.push_back(values[pos+1]);
                        if(!token[first+r])break;
                    }
                }
                // With at most two lines the live range is always contiguous.
                if(!token[first]){
                    if(active==1 || !token[1])return;
                    first=1;
                    active=1;
                }else if(active==2 && !token[1])active=1;
            }
        }
    }

    Tensor block(const Tensor& x,const S& p,U stride=1,U act=1){
        return product(x,p+".conv",false,stride,stride,nullptr,act,p+".bn");
    }
    void insert(const Tensor& dst,const Tensor& src,U channel){
        require(dst.h==src.h && dst.w==src.w && channel+src.c<=dst.c,"concat shape");
        flat(Point,src.size(),{9,src.addr(),dst.addr(),src.size(),src.c,dst.c,channel});
    }
    Tensor stem(Tensor x){
        S p="backbone.features.stem.stem";
        x=block(x,p+"1",2);
        // Pool and 2b write disjoint channel ranges in the concatenated feature map.
        auto cat=alloc(x.h,x.w,2*x.c);
        Tensor right{x.h,x.w,x.c,cat.storage,x.c,cat.c};
        product(block(x,p+"2a"),p+"2b.conv",false,1,1,&right,1,p+"2b.bn");
        flat(Spatial,x.size(),{2,x.addr(),cat.addr(),x.size(),x.h,x.w,x.c,x.w,cat.c});
        x={};
        return block(block(cat,p+"3",2),p+"4");
    }
    Tensor stage(Tensor x,int s){
        S name="stages_"+std::to_string(s),p="backbone.features."+name;
        if(s)x=block(x,p+".downsample",2,0);
        for(int b=0;b<(s==2?3:1);b++){
            S q=p+".blocks."+std::to_string(b);
            U channels=U(det.at(q+".aggregation.0.conv.weight").shape.at(1));
            auto cat=alloc(x.h,x.w,channels);
            insert(cat,x,0);
            U cursor=x.c;
            Tensor z=x;
            for(int l=0;l<6;l++){
                S k=q+".layers."+std::to_string(l);
                if(s==2){
                    z=block(z,k+".conv1",1,0);
                    k+=".conv2";
                }
                // Each layer writes its own channel range. Later layers read
                // earlier ranges with the parent stride until aggregation.
                U n=U(det.at(k+".conv.weight").shape.at(0));
                require(n%4==0 && cursor+n<=channels && channels%4==0,"aggregation slice");
                Tensor slice{x.h,x.w,n,cat.storage,cursor,channels};
                z=product(z,k+".conv",false,1,1,&slice,1,k+".bn");
                cursor+=z.c;
            }
            require(cursor==channels,"aggregation channels");
            auto reduced=block(cat,q+".aggregation.0");
            // Later blocks add the activated result to the previous block.
            S out=q+".aggregation.1";
            if(b)product(reduced,out+".conv",false,1,1,&x,9,out+".bn");
            else x=block(reduced,out);
        }
        if(s){
            S a="backbone.dcn_adapters."+name+".";
            auto y=product(x,a+"reduce",false,1,1,nullptr,1,a+"bn1");
            auto d=product(y,a+"dcn.conv_offset",true);
            auto patch=alloc(y.h,y.w,9*y.c);
            flat(Spatial,patch.size(),{4,y.addr(),patch.addr(),patch.size(),y.h,y.w,y.c,y.w,d.addr(),d.c});
            auto z=alloc(y.h,y.w,y.c);
            gpu->run(Wide,(y.c+63)/64,(y.h*y.w+63)/64,
                     {patch.addr(),at(a+"dcn.weight"),z.addr(),y.h*y.w,y.c,9*y.c,1,9*y.c});
            product(bn(z,a+"bn2",1),a+"expand",false,1,1,&x,3,a+"bn3");
        }
        return x;
    }
    Tensor resize(const std::vector<U>& data,U h,U w,const rec::Crop& img){
        params=&det;
        batch=1;
        auto image=alloc(1600,1600,3);
        U channels=img.format==rec::Format::Gray?1:3;
        Device::Rows rows{img.data,img.stride,size_t(img.w)*channels,size_t(img.h)};
        auto source=alloc(1,1,U(data.size()+rows.words()));
        gpu->beginInput(source.addr(),data.data(),data.size(),rows);
        flat(Resize,1600*1600,{source.addr(),image.addr(),w,h,U(img.w),channels,
                               U(img.format==rec::Format::BGR),source.addr()+U(data.size())});
        return image;
    }
    V detect(Tensor image,U h,U w){
        auto x=stem(std::move(image));
        for(int s=0;s<3;s++)x=stage(std::move(x),s);
        x=product(product(x,"neck.lateral_convs.0.conv",true),"neck.fpn_convs.0.conv",true);
        auto y=alloc(400,400,x.c);
        flat(Spatial,y.size(),{3,x.addr(),y.addr(),y.size(),x.h,x.w,x.c,y.w});
        for(int i=0;i<2;i++)y=product(y,"bbox_head.cls_convs."+std::to_string(i)+".conv",true,1,1,nullptr,6);
        auto out=product(y,"det_head",true);
        constexpr U capacity=4096;
        auto packed=alloc(1,1,1+17*capacity);
        U rows=(h+3)/4,cols=(w+3)/4;
        gpu->run(Compact,1,1,{out.addr(),packed.addr(),0});
        gpu->run(Compact,(rows*400+127)/128,1,{out.addr(),packed.addr(),rows*400,cols,capacity});
        auto records=gpu->read(packed.addr(),packed.size());
        U count;
        std::memcpy(&count,records.data(),sizeof(count));
        if(count<=capacity){
            records.resize(1+17*count);
            return records;
        }
        // Never truncate before the exact CPU score sort.
        gpu->begin();
        auto full=gpu->read(out.addr(),out.size());
        records.resize(1+17*rows*cols);
        U pos=1;
        for(U r=0;r<rows;r++)for(U col=0;col<cols;col++){
            U i=r*400+col;
            records[pos++]=float(i);
            std::copy_n(full.data()+16*i,16,records.data()+pos);
            pos+=16;
        }
        return records;
    }
};
Graph::Graph(int index,uint64_t budget,const Weights* det,const Weights* rec):
    impl(std::make_unique<Impl>(index,budget,det,rec)){}
Graph::~Graph()=default;
const Device& Graph::device()const{return *impl->gpu;}
V Graph::detect(const V& v,U h,U w){
    return impl->detect(impl->input(v,1600,1600,impl->det),h,w);
}
V Graph::detectPacked(const std::vector<U>& data,U h,U w,const rec::Crop& img){
    return impl->detect(impl->resize(data,h,w,img),h,w);
}
bool Graph::canPair(U h,U w)const{
    // Keep smaller user-specified workspaces on the original single-line path.
    return impl->gpu->capacity-impl->start >= (h*w<=8192?32u:64u)*MiB;
}
V Graph::recognize(const V& v,U h,U w,rec::Encoder::Generation* ar,const V* second){
    require(h && w && h<=64 && w<=640 && h%8==0 && w%4==0 && h*w<=20480 && v.size()==3*h*w,"input dimensions");
    require(!second || (second->size()==v.size() && canPair(h,w)),"paired REC input");
    U lines=second?2:1;
    V nhwc(lines*v.size());
    for(U line=0;line<lines;line++){
        const auto& src=line?*second:v;
        for(U i=0;i<h*w;i++)for(U c=0;c<3;c++)
            nhwc[line*v.size()+3*i+c]=src[c*h*w+i];
    }
    auto x=impl->encode(impl->input(nhwc,lines*h,w,impl->rec,lines));
    if(!ar)return impl->ctc(x);
    impl->generate(x,ar);
    return {};
}
}
