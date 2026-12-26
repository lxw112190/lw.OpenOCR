#include "device.h"
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include "shaders.inc"
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace lw::gpu {
namespace {
void check(VkResult r,const char* operation){
    if(r==VK_ERROR_OUT_OF_DEVICE_MEMORY || r==VK_ERROR_OUT_OF_HOST_MEMORY)throw std::bad_alloc();
    if(r!=VK_SUCCESS)throw Error(std::string(operation)+(r==VK_ERROR_DEVICE_LOST?" device lost":" failed")+" (VkResult "+std::to_string(r)+")");
}
#define VK(call) check((call),#call)
struct Instance {
    VkInstance vk{};
    Instance(){
#ifdef _WIN32
        // Keep a loader reference while the delay-loaded imports can be called.
        static HMODULE loader=LoadLibraryExW(L"vulkan-1.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!loader)throw Error("Vulkan loader missing");
#endif
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName="lw.OpenOCR";
        app.apiVersion=VK_API_VERSION_1_1;
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pApplicationInfo=&app;
        VK(vkCreateInstance(&ci,nullptr,&vk));
    }
    ~Instance(){vkDestroyInstance(vk,nullptr);}
};
struct Physical {
    VkPhysicalDevice gpu;
    Adapter desc;
    U family;
    U limit;
};
std::vector<Physical> list(VkInstance vk){
    U n=0;
    VK(vkEnumeratePhysicalDevices(vk,&n,nullptr));
    std::vector<VkPhysicalDevice> devices(n);
    if(n)VK(vkEnumeratePhysicalDevices(vk,&n,devices.data()));
    std::vector<Physical> out;
    for(U i=0;i<n;i++){
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(devices[i],&p);
        auto& lim=p.limits;
        if(p.apiVersion<VK_API_VERSION_1_1 || p.deviceType==VK_PHYSICAL_DEVICE_TYPE_CPU ||
           lim.maxComputeWorkGroupInvocations<128 || lim.maxComputeWorkGroupSize[0]<128 ||
           lim.maxComputeSharedMemorySize<9216)continue;
        U count=0;
        vkGetPhysicalDeviceQueueFamilyProperties(devices[i],&count,nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(devices[i],&count,families.data());
        for(U j=0;j<count;j++)if(families[j].queueFlags&VK_QUEUE_COMPUTE_BIT){
            out.push_back({devices[i],{int(i),p.deviceName,p.deviceType==VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU},j,lim.maxStorageBufferRange});
            break;
        }
    }
    return out;
}
constexpr U staging=Device::stagingWords;
struct Buffer {VkBuffer handle{}; VkDeviceMemory memory{};};
}
std::vector<Adapter> enumerate(){
    Instance instance;
    std::vector<Adapter> out;
    for(auto& p:list(instance.vk))out.push_back(p.desc);
    return out;
}

struct Device::State {
    Instance instance;
    VkDevice dev{};
    VkQueue queue{};
    VkCommandPool pool{};
    VkCommandBuffer cmd{};
    VkFence fence{};
    VkDescriptorPool descriptorPool{};
    VkDescriptorSetLayout setLayout{};
    VkDescriptorSet set{};
    VkPipelineLayout layout{};
    VkPipeline pipelines[Count]{};
    Buffer data,host;
    void* mapped{};
    // Optional diagnostics only. Queue timestamps include inter-dispatch
    // barriers. They are never used for application timing or scheduling.
    VkQueryPool queries{};
    float tick=0;
    uint64_t mask=0;
    static constexpr U maxOps=1024;
    const char* kernelNames[Count]{};
    struct Sample {U kernel,p3,p4,p5,p6;};
    std::vector<Sample> samples;
    bool lost=false;
    ~State(){
        if(!dev)return;
        vkDeviceWaitIdle(dev);
        if(queries)vkDestroyQueryPool(dev,queries,nullptr);
        if(mapped)vkUnmapMemory(dev,host.memory);
        vkDestroyCommandPool(dev,pool,nullptr);
        vkDestroyFence(dev,fence,nullptr);
        for(auto p:pipelines)vkDestroyPipeline(dev,p,nullptr);
        vkDestroyPipelineLayout(dev,layout,nullptr);
        vkDestroyDescriptorPool(dev,descriptorPool,nullptr);
        vkDestroyDescriptorSetLayout(dev,setLayout,nullptr);
        for(auto b:{host,data}){
            vkDestroyBuffer(dev,b.handle,nullptr);
            vkFreeMemory(dev,b.memory,nullptr);
        }
        vkDestroyDevice(dev,nullptr);
    }
    void buffer(Buffer& b,VkPhysicalDevice gpu,VkDeviceSize bytes,bool cpu){
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size=bytes;
        info.usage=VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if(!cpu)info.usage|=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        VK(vkCreateBuffer(dev,&info,nullptr,&b.handle));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev,b.handle,&req);
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(gpu,&mp);
        // Staging must be coherent. Never read non-coherent memory without invalidation.
        U flags=cpu?VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT:VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        for(U i=0;i<mp.memoryTypeCount;i++){
            if(!(req.memoryTypeBits&(1u<<i)) || (mp.memoryTypes[i].propertyFlags&flags)!=flags)continue;
            VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            alloc.memoryTypeIndex=i;
            alloc.allocationSize=req.size;
            VK(vkAllocateMemory(dev,&alloc,nullptr,&b.memory));
            VK(vkBindBufferMemory(dev,b.handle,b.memory,0));
            return;
        }
        throw Error("Vulkan memory type unavailable");
    }
    void pipeline(Kernel k,const U* code,size_t bytes){
        VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        info.codeSize=bytes;
        info.pCode=code;
        VkShaderModule mod{};
        VK(vkCreateShaderModule(dev,&info,nullptr,&mod));
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.layout=layout;
        ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module=mod;
        ci.stage.pName="main";
        // Compile the one- and two-line AR loops from a single shader.
        const U lines=k==VectorPair?2u:1u;
        const VkSpecializationMapEntry entry{0,0,sizeof(lines)};
        const VkSpecializationInfo spec{1,&entry,sizeof(lines),&lines};
        if(k==Vector || k==VectorPair)ci.stage.pSpecializationInfo=&spec;
        auto r=vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&ci,nullptr,&pipelines[k]);
        vkDestroyShaderModule(dev,mod,nullptr);
        check(r,"compute pipeline");
    }
    void barrier(VkPipelineStageFlags from,VkAccessFlags a,VkPipelineStageFlags to,VkAccessFlags b){
        VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        m.srcAccessMask=a;
        m.dstAccessMask=b;
        vkCmdPipelineBarrier(cmd,from,to,0,1,&m,0,nullptr,0,nullptr);
    }
    void submit(){
        VK(vkEndCommandBuffer(cmd));
        VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        info.commandBufferCount=1;
        info.pCommandBuffers=&cmd;
        lost=true;
        VK(vkResetFences(dev,1,&fence));
        VK(vkQueueSubmit(queue,1,&info,fence));
        VK(vkWaitForFences(dev,1,&fence,VK_TRUE,UINT64_MAX));
        lost=false;
        if(!samples.empty()){
            std::vector<uint64_t> stamps(samples.size()+1);
            VK(vkGetQueryPoolResults(dev,queries,0,U(stamps.size()),stamps.size()*sizeof(uint64_t),
                                     stamps.data(),sizeof(uint64_t),VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT));
            for(size_t i=0;i<samples.size();i++){
                auto& t=samples[i];
                double ms=double((stamps[i+1]-stamps[i])&mask)*tick/1e6;
                std::fprintf(stderr,"LWOCR_VK %s %u %u %u %u %.6f\n",
                             kernelNames[t.kernel],t.p3,t.p4,t.p5,t.p6,ms);
            }
            samples.clear();
        }
    }
};

Device::Device(int index,U floats):state(std::make_unique<State>()),capacity(floats){
    auto& s=*state;
    auto devices=list(s.instance.vk);
    auto p=devices.end();
    for(auto i=devices.begin();i!=devices.end();++i){
        if(index>=0 && index!=i->desc.index)continue;
        if(uint64_t(floats)*4>i->limit)continue;
        if(p==devices.end() || (!p->desc.discrete && i->desc.discrete))p=i;
    }
    if(p==devices.end())throw Error("Vulkan GPU unavailable or storage buffer range too small");
    adapter=p->desc;
    float priority=1;
    VkDeviceQueueCreateInfo queue{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue.queueFamilyIndex=p->family;
    queue.queueCount=1;
    queue.pQueuePriorities=&priority;
    VkDeviceCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    info.queueCreateInfoCount=1;
    info.pQueueCreateInfos=&queue;
    VK(vkCreateDevice(p->gpu,&info,nullptr,&s.dev));
    vkGetDeviceQueue(s.dev,p->family,0,&s.queue);
    const char* profile=std::getenv("LWOCR_VULKAN_PROFILE");
    if(profile && std::strcmp(profile,"1")==0){
        U count=0;
        vkGetPhysicalDeviceQueueFamilyProperties(p->gpu,&count,nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(p->gpu,&count,families.data());
        U bits=families[p->family].timestampValidBits;
        if(bits){
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(p->gpu,&props);
            s.tick=props.limits.timestampPeriod;
            s.mask=UINT64_MAX>>(64-bits);
            VkQueryPoolCreateInfo pool{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            pool.queryType=VK_QUERY_TYPE_TIMESTAMP;
            pool.queryCount=State::maxOps+1;
            VK(vkCreateQueryPool(s.dev,&pool,nullptr,&s.queries));
            s.samples.reserve(State::maxOps);
        }
    }
    s.buffer(s.data,p->gpu,4ull*floats,false);
    s.buffer(s.host,p->gpu,4ull*staging,true);
    VK(vkMapMemory(s.dev,s.host.memory,0,VK_WHOLE_SIZE,0,&s.mapped));
    VkDescriptorSetLayoutBinding binding{0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
    VkDescriptorSetLayoutCreateInfo sl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    sl.bindingCount=1;
    sl.pBindings=&binding;
    VK(vkCreateDescriptorSetLayout(s.dev,&sl,nullptr,&s.setLayout));
    VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1};
    VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dp.maxSets=dp.poolSizeCount=1;
    dp.pPoolSizes=&size;
    VK(vkCreateDescriptorPool(s.dev,&dp,nullptr,&s.descriptorPool));
    VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    da.descriptorPool=s.descriptorPool;
    da.descriptorSetCount=1;
    da.pSetLayouts=&s.setLayout;
    VK(vkAllocateDescriptorSets(s.dev,&da,&s.set));
    VkDescriptorBufferInfo db{s.data.handle,0,VK_WHOLE_SIZE};
    VkWriteDescriptorSet wr{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    wr.dstSet=s.set;
    wr.descriptorCount=1;
    wr.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    wr.pBufferInfo=&db;
    vkUpdateDescriptorSets(s.dev,1,&wr,0,nullptr);
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,128};
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.setLayoutCount=pl.pushConstantRangeCount=1;
    pl.pSetLayouts=&s.setLayout;
    pl.pPushConstantRanges=&range;
    VK(vkCreatePipelineLayout(s.dev,&pl,nullptr,&s.layout));
    VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool.queueFamilyIndex=p->family;
    pool.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VK(vkCreateCommandPool(s.dev,&pool,nullptr,&s.pool));
    VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ca.commandPool=s.pool;
    ca.commandBufferCount=1;
    VK(vkAllocateCommandBuffers(s.dev,&ca,&s.cmd));
    VkFenceCreateInfo fc{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK(vkCreateFence(s.dev,&fc,nullptr,&s.fence));
#define CREATE(name) do { s.kernelNames[name]=#name; s.pipeline(name,code##name,sizeof(code##name)); } while(false)
    CREATE(Gemm); CREATE(Point); CREATE(Spatial); CREATE(Attention); CREATE(Normalize); CREATE(Vector);
    s.kernelNames[VectorPair]="VectorPair";
    s.pipeline(VectorPair,codeVector,sizeof(codeVector));
    CREATE(Tile); CREATE(Softmax); CREATE(Top); CREATE(Wide); CREATE(Narrow); CREATE(Compact); CREATE(Depthwise); CREATE(Resize); CREATE(Qkv);
#undef CREATE
}
Device::~Device()=default;

void Device::begin(){
    auto& s=*state;
    if(s.lost)throw Error("Vulkan submission failed, recreate engine");
    s.samples.clear();
    VK(vkResetCommandBuffer(s.cmd,0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK(vkBeginCommandBuffer(s.cmd,&bi));
    vkCmdBindDescriptorSets(s.cmd,VK_PIPELINE_BIND_POINT_COMPUTE,s.layout,0,1,&s.set,0,nullptr);
    s.barrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_ACCESS_MEMORY_WRITE_BIT,
              VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT);
}
// Stage one image in the same submission as its compute and readback.
void Device::beginInput(U dst,const void* data,size_t words,Rows rows){
    if(rows.height && (!rows.data || !rows.bytes || rows.stride<rows.bytes ||
                       rows.height>4ull*staging/rows.bytes))throw Error("invalid input rows");
    size_t total=words+rows.words();
    if(words>staging || total>staging || dst>capacity || total>capacity-dst)
        throw Error("input exceeds GPU buffer");
    begin();
    auto& s=*state;
    VkBufferCopy region{0,4ull*dst,4ull*total};
    std::memcpy(s.mapped,data,words*4);
    if(rows.height){
        auto* pixels=static_cast<uint8_t*>(s.mapped)+words*4;
        if(rows.stride==rows.bytes)std::memcpy(pixels,rows.data,rows.bytes*rows.height);
        else for(size_t y=0;y<rows.height;y++)
            std::memcpy(pixels+y*rows.bytes,rows.data+y*rows.stride,rows.bytes);
        std::memset(pixels+rows.bytes*rows.height,0,rows.words()*4-rows.bytes*rows.height);
    }
    vkCmdCopyBuffer(s.cmd,s.host.handle,s.data.handle,1,&region);
    s.barrier(VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
}
void Device::upload(U dst,const V& values){
    if(dst>capacity || values.size()>capacity-dst)throw Error("upload exceeds GPU buffer");
    for(size_t i=0;i<values.size();i+=staging){
        auto& s=*state;
        begin();
        auto bytes=4*std::min<size_t>(staging,values.size()-i);
        std::memcpy(s.mapped,values.data()+i,bytes);
        VkBufferCopy region{0,4ull*(dst+i),bytes};
        vkCmdCopyBuffer(s.cmd,s.host.handle,s.data.handle,1,&region);
        s.submit();
    }
}
void Device::run(Kernel k,U x,U y,std::initializer_list<U> args){
    auto& s=*state;
    if(!x || !y || x>65535 || y>65535 || args.size()>32)throw Error("Vulkan dispatch bounds");
    U params[32]{};
    std::copy(args.begin(),args.end(),params);
    if(s.queries && s.samples.empty()){
        vkCmdResetQueryPool(s.cmd,s.queries,0,State::maxOps+1);
        vkCmdWriteTimestamp(s.cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,s.queries,0);
    }
    vkCmdBindPipeline(s.cmd,VK_PIPELINE_BIND_POINT_COMPUTE,s.pipelines[k]);
    vkCmdPushConstants(s.cmd,s.layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),params);
    vkCmdDispatch(s.cmd,x,y,1);
    s.barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
    if(s.queries && s.samples.size()<State::maxOps){
        s.samples.push_back({U(k),params[3],params[4],params[5],params[6]});
        vkCmdWriteTimestamp(s.cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,s.queries,U(s.samples.size()));
    }
    ++dispatches;
}
V Device::read(U offset,U length){
    if(length>staging || offset>capacity || length>capacity-offset)throw Error("Vulkan readback bounds");
    auto& s=*state;
    s.barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
              VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferCopy region{4ull*offset,0,4ull*length};
    vkCmdCopyBuffer(s.cmd,s.data.handle,s.host.handle,1,&region);
    s.barrier(VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
              VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
    s.submit();
    auto* data=static_cast<float*>(s.mapped);
    return V(data,data+length);
}
}
