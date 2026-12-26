#extension GL_EXT_control_flow_attributes : require
// The graph guarantees 16-byte alignment and full IC16 reductions.
// TILE is 32 or 64. Each lane accumulates TILE/8 rows by four channels.
layout(binding=0,std430) buffer Heap {vec4 a[];};
layout(push_constant) uniform Params {uint p[32];};
layout(local_size_x=TILE/4,local_size_y=8) in;
shared vec4 lhs[4][TILE+1];
shared vec4 rhs[16][TILE/4];

uint address(uint row,uint tap){
    if(row>=p[3])return 0;
    // Optional input/output pitches (in floats) for DET channel views.
    uint stride=p[18]!=0?p[18]:p[7];
    if(p[6]==1)return (p[0]+row*stride)/4;
    uint k=p[6],x=row%p[10]*p[11]+tap%k-(k-1)/2;
    uint y=row/p[10]*p[12]+tap/k-(k-1)/2;
    if(x>=p[8] || y>=p[9])return 0;
    return (p[0]+(y*p[8]+x)*stride)/4;
}
void main(){
    uint x=gl_LocalInvocationID.x,y=gl_LocalInvocationID.y;
    uint m=gl_WorkGroupID.y*TILE,n=gl_WorkGroupID.x*(TILE/4)+x;
    uint r=gl_LocalInvocationIndex/4,lane=gl_LocalInvocationIndex%4;
    uint pitch=p[4]/4;
    vec4 acc[TILE/8];
    for(int j=0;j<TILE/8;j++)acc[j]=vec4(0);
    for(uint tap=0;tap<p[6]*p[6];tap++){
        uint src0=address(m+r,tap),src1=address(m+r+TILE/2,tap);
        for(uint k=0;k<p[7];k+=16){
            vec4 u=src0==0?vec4(0):a[src0+k/4+lane];
            vec4 v=src1==0?vec4(0):a[src1+k/4+lane];
            lhs[lane][r]=u;
            lhs[lane][r+TILE/2]=v;
            uint w=p[1]/4+(tap*p[7]+k+y)*pitch+n;
            rhs[y][x]=n<pitch?a[w]:vec4(0);
            rhs[y+8][x]=n<pitch?a[w+8*pitch]:vec4(0);
            barrier();
            [[unroll]] for(uint d=0;d<4;d++){
                vec4 b0=rhs[d*4][x],b1=rhs[d*4+1][x];
                vec4 b2=rhs[d*4+2][x],b3=rhs[d*4+3][x];
                for(uint j=0;j<TILE/8;j++){
                    vec4 v=lhs[d][y+j*8];
                    acc[j]+=v.x*b0;
                    acc[j]+=v.y*b1;
                    acc[j]+=v.z*b2;
                    acc[j]+=v.w*b3;
                }
            }
            barrier();
        }
    }
    if(n>=pitch)return;
    vec4 b=p[13]==0?vec4(0):a[p[13]/4+n];
    // p[14] selects the epilogue. Optional BN parameters are aligned
    // like weights; zero is the reserved absent-parameter address.
    uint op=p[14];
    vec4 mean,scale,shift;
    if(p[15]!=0){
        mean=a[p[15]/4+n];
        scale=a[p[16]/4+n];
        shift=a[p[17]/4+n];
    }
#ifdef QKV
    uint tokens=p[20],dim=p[4]/3,pairIndex=n*2%16;
    vec2 freq=pow(vec2(10000.0),-vec2(pairIndex%8,pairIndex%8+1)/8);
#endif
    for(uint j=0;j<TILE/8;j++){
        uint row=m+y+j*8;
        if(row>=p[3])continue;
        uint dst=p[2]/4+row*(p[19]!=0?p[19]/4:pitch)+n;
        vec4 z=acc[j]+b;
#ifdef QKV
        // Encoder output layout: [line, Q/K/V, head, token, 8 vec4].
        uint token=row%tokens;
        if(op==8){
            // Cross attention reuses visual KV at every decoding step.
            // K: [head, channel4, token, 4], V: [head, token, channel4, 4].
            uint base=p[2]/4+row/tokens*tokens*pitch;
            uint pos=n<pitch/2?n*tokens+token:(n/8*tokens+token)*8+n%8;
            a[base+pos]=z;
            continue;
        }
        if(n*4<2*dim){
            float coord=float(pairIndex<8?token/p[8]:token%p[8]);
            vec2 angle=coord*freq;
            vec2 co=cos(angle),si=sin(angle);
            z=vec4(z.xz*co-z.yw*si,z.xz*si+z.yw*co).xzyw;
        }
        dst=p[2]/4+row/tokens*tokens*pitch+(n/8*tokens+token)*8+n%8;
#else
        if(p[15]!=0){
            z=(z-mean)*scale+shift;
            if(op==1 || op==9)z=max(z,vec4(0));
            if(op==3 || op==9)z+=a[dst];
        }else if(op==1)z+=a[dst];
        else if(op==6)z=max(z,vec4(0));
        else if(op==4){
            vec4 gate=a[dst];
            z=gate/(1+exp(-gate))*z;
        }
#endif
        a[dst]=z;
    }
}
