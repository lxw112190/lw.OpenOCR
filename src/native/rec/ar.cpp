#include "encoder.h"
#include "tile.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace lw::rec {
namespace {
constexpr int dim=384, head=32, limit=200, classes=19685;
struct Cache {
    Vec visual;
    Vec history;
    std::string prefix;
};

void add(Vec& x,const Vec& delta){
    for(int i=0;i<dim;i++)x[i]+=delta[i];
}

// K and V are consecutive dim-wide slices of each position.
Vec attend(const float* q,const Vec& kv,Vec& scores){
    int length=int(kv.size()/(2*dim));
    scores.resize(length);
    Vec out(dim);
    for(int h=0;h<dim;h+=head){
        for(int j=0;j<length;j++){
            auto k=kv.data()+j*2*dim+h;
            float dot=0;
            for(int d=0;d<head;d++)dot+=q[h+d]*k[d];
            scores[j]=dot/std::sqrt(float(head));
        }
        float peak=*std::max_element(scores.begin(),scores.end());
        double total=0;
        for(float& v:scores)total+=(v=std::exp(v-peak));
        for(int j=0;j<length;j++){
            auto v=kv.data()+j*2*dim+dim+h;
            float p=float(scores[j]/total);
            for(int d=0;d<head;d++)out[h+d]+=p*v[d];
        }
    }
    return out;
}

void rotate(Vec& qkv,int step){
    for(int i=0;i<head;i+=2){
        float angle=step*(1.f/std::pow(10000.f,float(i)/head));
        float cs=std::cos(angle),sn=std::sin(angle);
        for(int j=i;j<2*dim;j+=head){
            float a=qkv[j],b=qkv[j+1];
            qkv[j]=a*cs-b*sn;
            qkv[j+1]=a*sn+b*cs;
        }
    }
}
}

Encoder::Generation Encoder::generate(const Vec& memory) const {
    if(memory.empty() || memory.size()%(dim*4))
        throw std::logic_error("invalid AR visual memory");
    std::array<Cache,2> layers;
    for(size_t i=0;i<layers.size();i++){
        auto& layer=layers[i];
        layer.prefix="decoder.decoder."+std::to_string(i)+".";
        layer.visual=linear(memory,layer.prefix+"cross_attn.kv",dim,dim*2,false);
        layer.history.reserve(limit*dim*2);
    }
    auto token_linear=[&](const Vec& input,const std::string& name,int out){
        if(!cpu.packed())return linear(input,name,int(input.size()),out,false);
        const auto& w=param(name+".weight");
        int k=int(input.size()),n=(out+7)&~7;
        if(w.size()!=size_t(k)*n)throw std::logic_error("invalid AR projection");
        Vec y(n);
#if defined(_M_X64) || defined(__x86_64__)
        if(cpu.avx2())avx_token(input.data(),w.data(),y.data(),k,n);
        else
#endif
        for(int j=0;j<n;j+=8){
            for(int i=0;i<k;i++)for(int t=0;t<8;t++)
                y[j+t]+=input[i]*w[j*k+i*8+t];
        }
        y.resize(out);
        return y;
    };
    const auto& embedding=param("decoder.embedding.weight");
    size_t token=classes; // BOS
    Generation result;
    Vec scores;
    for(int step=0;step<limit;step++){
        auto start=embedding.begin()+token*dim;
        Vec x(start,start+dim);
        for(auto& layer:layers){
            const auto& p=layer.prefix;
            Vec z=x;
            norm(z,p+"norm1",dim);
            auto qkv=token_linear(z,p+"self_attn.qkv",3*dim);
            rotate(qkv,step);
            layer.history.insert(layer.history.end(),qkv.begin()+dim,qkv.end());
            add(x,token_linear(attend(qkv.data(),layer.history,scores),p+"self_attn.out_proj",dim));
            z=x;
            norm(z,p+"norm2",dim);
            auto q=token_linear(z,p+"cross_attn.q",dim);
            add(x,token_linear(attend(q.data(),layer.visual,scores),p+"cross_attn.out_proj",dim));
            z=x;
            norm(z,p+"norm3",dim);
            auto gate=token_linear(z,p+"ffn.w1",1024);
            auto value=token_linear(z,p+"ffn.w3",1024);
            for(size_t j=0;j<gate.size();j++)
                gate[j]=gate[j]/(1.f+std::exp(-gate[j]))*value[j];
            add(x,token_linear(gate,p+"ffn.w2",dim));
        }
        norm(x,"decoder.norm_out",dim);
        auto logits=token_linear(x,"decoder.tgt_word_prj",classes);
        token=size_t(std::max_element(logits.begin(),logits.end())-logits.begin());
        double total=0;
        for(float v:logits)total+=std::exp(v-logits[token]);
        if(!std::isfinite(total))throw std::runtime_error("nonfinite AR logits");
        result.ids.push_back(token);
        result.probabilities.push_back(float(1.0/total));
        if(token==0)break;
    }
    return result;
}
}
