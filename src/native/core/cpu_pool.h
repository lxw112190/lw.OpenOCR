#pragma once
#include "profile.h"
#include <algorithm>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace lw {
// One synchronous caller per context. The caller owns lane zero. A nested
// operator stays on its current lane when REC is already parallel across lines.
class CpuPool {
    using Job=std::function<void(int,int)>;
    inline static thread_local bool inside=false;
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable ready,finished;
    const Job* job=nullptr;
    std::exception_ptr failure;
    unsigned generation=0;
    int active=0,remaining=0;
    bool stopping=false;
#ifdef LWOCR_TRACE
    profile::Run* trace=nullptr;
#endif

    void execute(int lane) noexcept {
#ifdef LWOCR_TRACE
        profile::Bind bind(trace,lane);
        LW_SCOPE("worker");
#endif
        inside=true;
        try { (*job)(lane,active); }
        catch(...) {
            std::lock_guard<std::mutex> lock(mutex);
            if(!failure)failure=std::current_exception();
        }
        inside=false;
    }
    void loop(int lane) {
        unsigned seen=0;
        std::unique_lock<std::mutex> lock(mutex);
        for(;;){
            ready.wait(lock,[&]{return stopping || generation!=seen;});
            if(stopping)return;
            seen=generation;
            if(lane>=active)continue;
            lock.unlock();
            execute(lane);
            lock.lock();
            if(--remaining==0)finished.notify_one();
        }
    }
    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping=true;
        }
        ready.notify_all();
        for(auto& thread:workers)thread.join();
    }
public:
    explicit CpuPool(int threads) {
        try {
            for(int i=1;i<threads;++i)workers.emplace_back([this,i]{loop(i);});
        } catch(...) {stop();throw;}
    }
    ~CpuPool(){stop();}
    CpuPool(const CpuPool&)=delete;
    CpuPool& operator=(const CpuPool&)=delete;
    int size() const {return int(workers.size())+1;}
    bool available() const {return !inside && !workers.empty();}
    void run(int count,const Job& fn) {
        if(count<=0)return;
        if(count==1 || !available()){fn(0,1);return;}
        std::unique_lock<std::mutex> lock(mutex);
        LW_SCOPE("parallel");
#ifdef LWOCR_TRACE
        trace=profile::run;
#endif
        active=std::min(count,size());
        remaining=active-1;
        failure=nullptr;
        job=&fn;
        ++generation;
        lock.unlock();
        ready.notify_all();
        execute(0);
        lock.lock();
        finished.wait(lock,[&]{return remaining==0;});
        job=nullptr;
        if(failure)std::rethrow_exception(failure);
    }
};
}
