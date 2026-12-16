layout(binding=0,std430) buffer Heap {float a[];};
layout(push_constant) uniform Params {uint p[32];};
uint index1D(){return gl_GlobalInvocationID.x+gl_GlobalInvocationID.y*gl_NumWorkGroups.x*128;}
