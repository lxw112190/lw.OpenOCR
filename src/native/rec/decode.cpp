#include <atomic>
#include <array>
#include <chrono>
#include "decode.h"
#ifdef LWOCR_ENABLE_VULKAN
#include "graph.h"
#endif
#include <algorithm>
#include <cmath>
#include "unicode.inc"

namespace lw::rec {
namespace {
using Tokens = std::vector<size_t>;

// The pinned alphabet has exactly one Unicode scalar per nonblank entry.
uint32_t codepoint(const std::string& s) {
    if(s.empty() || s.size()>4) throw std::invalid_argument("not a character");
    uint32_t cp=uint8_t(s[0]) & (s.size()==1 ? 127 : (127u>>s.size()));
    for(size_t j=1;j<s.size();++j) cp=(cp<<6)|(s[j]&63);
    return cp;
}
template<size_t N> bool member(uint32_t cp,const uint32_t (&edges)[N]) {
    return (std::upper_bound(edges,edges+N,cp)-edges)%2!=0;
}

std::string clean(Tokens ids,const std::vector<std::string>& chars,float score) {
    size_t n=ids.size(), longest=0, unit=0;
    for(size_t p=1;p<=3 && p*4<=n;++p) {
        size_t len=p;
        while(len+p<=n && std::equal(ids.end()-len-p,ids.end()-len,ids.end()-p)) len+=p;
        if(len>=4*p && len>=8 && len*5>=n*3 && len>longest) {
            longest=len;
            unit=p;
        }
    }
    ids.resize(n-longest+unit);
    size_t first=ids.size(),last=0;
    bool alnum=false;
    std::string text;
    for(size_t i=0;i<ids.size();++i) {
        auto& token=chars[ids[i]];
        auto cp=codepoint(token);
        if(!member(cp,whitespace)) {
            first=std::min(first,i);
            last=i+1;
        }
        alnum|=member(cp,alphanumeric);
        text+=token;
    }
    if(!last || (longest && last-first<2) || (score<0.5f && !alnum)) return {};
    return text;
}
}

void CtcDecoder::append(const float* data,size_t size) {
    const size_t k=chars.size();
    if(!k || size%k) throw std::invalid_argument("invalid CTC dimensions");
    for(size_t i=0;i<size;i+=k) {
        const float* row=data+i;
        size_t best=0;
        for(size_t j=0;j<k;++j) {
            if(!std::isfinite(row[j])) throw std::runtime_error("nonfinite logits");
            if(row[j]>row[best]) best=j;
        }
        if(best && best!=prev) {
            double denominator=0;
            for(size_t j=0;j<k;++j) denominator+=std::exp(row[j]-row[best]);
            sum+=1.0/denominator;
            ids.push_back(best);
        }
        prev=best;
    }
}

Result CtcDecoder::finish() && {
    float score=ids.empty()?0.f:float(sum/ids.size());
    return {clean(std::move(ids),chars,score),score};
}

static Result decode_rows(const float* data,size_t size,const std::vector<std::string>& chars) {
    CtcDecoder decoder(chars);
    decoder.append(data,size);
    return std::move(decoder).finish();
}

Result decode(const Vec& logits,const std::vector<std::string>& chars) {
    return decode_rows(logits.data(),logits.size(),chars);
}

std::vector<Result> Recognizer::run(const std::vector<Crop>& images,size_t batch,lwocr_timing* timing) const {
    LW_SCOPE("rec");
    std::vector<Result> results(images.size());
    struct Job {size_t index,second;int h,w,count;};
    const auto groups=plan(images,batch);
    auto schedule=[&](bool combine){
        std::vector<Job> jobs;
        for(const auto& group:groups){
            for(size_t j=0;j<group.indices.size();){
                size_t i=group.indices[j++];
                bool pair=combine && j<group.indices.size();
#ifdef LWOCR_ENABLE_VULKAN
                if(pair && graph)pair=graph->canPair(group.h,group.w);
#endif
                jobs.push_back({i,pair?group.indices[j++]:i,group.h,group.w,pair?2:1});
            }
        }
        if(pool->size()>1)std::stable_sort(jobs.begin(),jobs.end(),[](auto a,auto b){
            return a.w*a.h*a.count>b.w*b.h*b.count;
        });
        return jobs;
    };
    auto jobs=schedule(pairs);
#if defined(LWOCR_REC_PAIR) && !defined(LWOCR_FORCE_PAIR)
    if(pairs && pool->size()>1 && jobs.size()<images.size()){
        // Estimate list scheduling in the same order as the atomic work queue.
        // Linear projections scale with tokens, attention with tokens squared.
        auto makespan=[&](const std::vector<Job>& queue){
            std::array<int64_t,8> loads{};
            for(const auto& job:queue){
                int64_t tokens=job.h*job.w/16;
                *std::min_element(loads.begin(),loads.begin()+pool->size())+=
                    job.count*tokens*(1024+tokens);
            }
            return *std::max_element(loads.begin(),loads.end());
        };
        auto singles=schedule(false);
        if(jobs.size()<size_t(pool->size()) || makespan(jobs)>makespan(singles))
            jobs.swap(singles);
    }
#endif
    std::atomic<size_t> next{0};
    auto worker=[&](){
      lwocr_timing local{};
      Vec workspace;
      for(;;){
        size_t index=next.fetch_add(1);
        if(index>=jobs.size())break;
        auto group=jobs[index];
        size_t i=group.index;
        LW_SCOPE("line","",int(i),group.h,group.w);
#ifdef LWOCR_TRACE
        if(group.count==2){LW_SCOPE("rec.pair","",int(group.second),group.h,group.w);}
#endif
        using Clock=std::chrono::steady_clock;
        auto t0=Clock::now();
        auto input=[&]{LW_SCOPE("resize");return preprocess(images[i]);}();
        Vec second;
        if(group.count==2){LW_SCOPE("resize");second=preprocess(images[group.second]);}
        auto t1=Clock::now();
        Clock::time_point t2;
        Vec logits;
        const bool stream=!graph && !ar && group.count==1 && encoder->stream_ctc();
        Clock::duration projected{};
        Encoder::Generation generated[2];
#ifdef LWOCR_ENABLE_VULKAN
        if(graph){
            logits=graph->recognize(input,group.h,group.w,ar?generated:nullptr,
                                    group.count==2?&second:nullptr);
            t2=Clock::now(); // GPU timing covers encoder and head together.
        }else
#endif
        {
            auto x=[&]{LW_SCOPE("stem");return stem->run(input,group.h,group.w);}();
            if(group.count==2){
                LW_SCOPE("stem");
                auto y=stem->run(second,group.h,group.w);
                x.insert(x.end(),y.begin(),y.end());
            }
            logits=encoder->forward(x,group.h/4,group.w/4,{},&t2,ar,group.count,stream?&workspace:nullptr);
            if(ar){LW_SCOPE("ar");generated[0]=encoder->generate(logits);}
        }
        auto t3=Clock::now();
        LW_SCOPE(stream?"ctc.stream":"decode");
        if(ar){
            for(int line=0;line<group.count;++line){
                auto& seq=generated[line];
                double sum=0;
                size_t count=0;
                while(count<seq.ids.size() && seq.ids[count]!=0){
                    sum+=seq.probabilities[count];
                    ++count;
                }
                seq.ids.resize(count);
                float score=count?float(sum/count):0.f;
                results[line?group.second:i]={clean(std::move(seq.ids),characters,score),score};
            }
        }else if(graph){
            // GPU returns one (class, probability) per timestep. Blank separates repeats.
            const size_t length=logits.size()/group.count;
            for(int line=0;line<group.count;++line){
                Tokens ids;
                size_t prev=0;
                double sum=0;
                for(size_t j=line*length;j<(line+1)*length;j+=2){
                    size_t id=size_t(logits[j]);
                    if(id && id!=prev){
                        ids.push_back(id);
                        sum+=logits[j+1];
                    }
                    prev=id;
                }
                float score=ids.empty()?0.f:float(sum/ids.size());
                results[line?group.second:i]={clean(std::move(ids),characters,score),score};
            }
        }else if(stream){
            // No full [width,19685] tensor. Each strip includes all classes,
            // so the greedy decision and denominator use their original order.
            constexpr int strip=48;
            CtcDecoder decoder(characters);
            const auto& features=logits;
            const int steps=group.w/4;
            for(int first=0;first<steps;first+=strip){
                auto begin=Clock::now();
                encoder->ctc_rows(features,first,std::min(strip,steps-first),workspace);
                projected+=Clock::now()-begin;
                LW_SCOPE("decode");
                decoder.append(workspace.data(),workspace.size());
            }
            results[i]=std::move(decoder).finish();
        }else if(group.count==2){
            const size_t length=logits.size()/2;
            results[i]=decode_rows(logits.data(),length,characters);
            results[group.second]=decode_rows(logits.data()+length,length,characters);
        }else results[i]=decode(logits,characters);
        if(timing) {
            using Ms=std::chrono::duration<double,std::milli>;
            local.preprocess_ms+=Ms(t1-t0).count();
            local.rec_encoder_ms+=Ms(t2-t1).count();
            local.rec_head_ms+=Ms(t3-t2+projected).count();
            local.decode_ms+=Ms(Clock::now()-t3-projected).count();
        }
    }
      return local;
    };
    std::array<lwocr_timing,8> counters{};
    pool->run(int(jobs.size()),[&](int lane,int){counters.at(lane)=worker();});
    auto merge=[&](lwocr_timing t){
        if(!timing)return;
        timing->preprocess_ms+=t.preprocess_ms;
        timing->rec_encoder_ms+=t.rec_encoder_ms;
        timing->rec_head_ms+=t.rec_head_ms;
        timing->decode_ms+=t.decode_ms;
    };
    for(const auto& counter:counters)merge(counter);
    return results;
}
}
