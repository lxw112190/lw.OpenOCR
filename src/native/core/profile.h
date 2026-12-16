#pragma once
// Dedicated profiling build only. Each lane owns a separate event stream.
#ifdef LWOCR_TRACE
#include <chrono>
#include <array>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <string>
namespace lw::profile {
using Clock=std::chrono::steady_clock;
struct Event {
    const char* op;
    std::string name;
    long long begin,end;
    size_t bytes,calls;
    int m,k,n;
};
struct alignas(64) Lane {
    size_t bytes=0,calls=0;
    std::vector<Event> events;
};
struct Run {
    Clock::time_point start=Clock::now();
    std::array<Lane,8> lanes;
};
inline thread_local Run* run=nullptr;
inline thread_local int lane=0;
inline thread_local bool recording=true;
struct Bind {
    Run* old=run;
    int previous=lane;
    Bind(Run* r,int i){run=r;lane=i;}
    ~Bind(){run=old;lane=previous;}
};
inline void allocated(size_t bytes){
    if(run && recording){
        auto& a=run->lanes[lane];
        a.bytes+=bytes;
        a.calls++;
    }
}
struct Request {
    Run data;
    Bind bind{&data,0};
    ~Request(){
        run=nullptr;
        auto path=std::getenv("LWOCR_TRACE_FILE");
        if(!path)return;
        auto f=std::fopen(path,"a");
        if(!f)return;
        std::fprintf(f,"request\n");
        int i=0;
        for(auto& l:data.lanes){
            for(auto& e:l.events)
                std::fprintf(f,"%d,%s,%s,%lld,%lld,%zu,%zu,%d,%d,%d\n",i,e.op,e.name.c_str(),
                    e.begin,e.end,e.bytes,e.calls,e.m,e.k,e.n);
            ++i;
        }
        std::fclose(f);
    }
};
class Scope {
    Lane* owner=nullptr;
    Event e{};
    long long now() const {return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-run->start).count();}
public:
    Scope(const char* op,const char* name="",int m=0,int k=0,int n=0) {
        if(!run)return;
        owner=&run->lanes[lane];
        recording=false;
        try { e={op,name,now(),0,owner->bytes,owner->calls,m,k,n}; }
        catch(...){recording=true;throw;}
        recording=true;
    }
    ~Scope(){
        if(!owner)return;
        e.end=now();
        e.bytes=owner->bytes-e.bytes;
        e.calls=owner->calls-e.calls;
        recording=false;
        try {owner->events.push_back(std::move(e));}catch(...){}
        recording=true;
    }
};
}
#define LW_JOIN_(a,b) a##b
#define LW_JOIN(a,b) LW_JOIN_(a,b)
#define LW_SCOPE(...) lw::profile::Scope LW_JOIN(timer_,__LINE__)(__VA_ARGS__)
#else
#define LW_SCOPE(...) ((void)0)
#endif
