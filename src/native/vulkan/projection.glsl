// The graph guarantees 16-byte alignment and full IC16 reductions.
// TILE is 32 or 64. Each lane accumulates TILE/8 rows by four channels.
layout(binding=0,std430) buffer Heap {vec4 a[];};
layout(push_constant) uniform Params {uint p[32];};
layout(local_size_x=TILE/4,local_size_y=8) in;
shared float lhs[16][TILE+1];
shared vec4 rhs[16][TILE/4];

uint address(uint row,uint tap){
    if(row>=p[3])return 0;
    if(p[6]==1)return (p[0]+row*p[7])/4;
    uint k=p[6],x=row%p[10]*p[11]+tap%k-(k-1)/2;
    uint y=row/p[10]*p[12]+tap/k-(k-1)/2;
    if(x>=p[8] || y>=p[9])return 0;
    return (p[0]+(y*p[8]+x)*p[7])/4;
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
            for(uint j=0;j<4;j++){
                lhs[lane*4+j][r]=u[j];
                lhs[lane*4+j][r+TILE/2]=v[j];
            }
            uint w=p[1]/4+(tap*p[7]+k+y)*pitch+n;
            rhs[y][x]=n<pitch?a[w]:vec4(0);
            rhs[y+8][x]=n<pitch?a[w+8*pitch]:vec4(0);
            barrier();
            for(uint d=0;d<16;d++){
                vec4 b=rhs[d][x];
                for(uint j=0;j<TILE/8;j++)acc[j]+=lhs[d][y+j*8]*b;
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
    for(uint j=0;j<TILE/8;j++){
        uint row=m+y+j*8;
        if(row>=p[3])continue;
        uint dst=p[2]/4+row*pitch+n;
        vec4 z=acc[j]+b;
        if(p[15]!=0){
            z=(z-mean)*scale+shift;
            if(op==1)z=max(z,vec4(0));
            if(op==3)z+=a[dst];
        }else if(op==1)z+=a[dst];
        else if(op==6)z=max(z,vec4(0));
        else if(op==4){
            vec4 gate=a[dst];
            z=gate/(1+exp(-gate))*z;
        }
        a[dst]=z;
    }
}
