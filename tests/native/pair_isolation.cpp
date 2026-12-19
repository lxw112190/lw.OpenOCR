#include "encoder.h"
#include <algorithm>
#include <iostream>

// Compare every pre-decode logit. A matching top-1 string can hide leakage.
int main(int argc,char** argv){
    if(argc!=2)return 2;
    auto cpu=lw::auto_cpu();
    if(!cpu.avx2())return 77;
    lw::Model model(argv[1],false);
    lw::rec::Encoder encoder(model.weights,cpu);
    lw::rec::Vec scratch;
    for(auto shape:{std::pair{10,28},std::pair{8,160},std::pair{8,32}}){
        auto [h,w]=shape;
        lw::rec::Vec a(h*w*128),b(a.size());
        for(size_t i=0;i<a.size();i++){
            a[i]=float(int(i*17%257)-128)/64;
            b[i]=float(int(i*31%53)-26)/17;
        }
        auto left=encoder.forward(a,h,w);
        auto right=encoder.forward(b,h,w);
        if(left==right)return 3;
        // Compare every vocabulary entry, including the short last strip.
        // Preserve scratch between different lines and after a wide input.
        auto features=encoder.forward(a,h,w,{},nullptr,false,1,&scratch);
        if(features.size()!=size_t(w)*256)return 5;
        for(int first=0;first<w;first+=48){
            const int rows=std::min(48,w-first);
            encoder.ctc_rows(features,first,rows,scratch);
            if(scratch.size()!=size_t(rows)*19685 ||
               !std::equal(scratch.begin(),scratch.end(),left.begin()+first*19685))return 6;
        }
        for(int swap=0;swap<2;swap++){
            auto input=a;
            input.insert(input.end(),b.begin(),b.end());
            auto both=encoder.forward(input,h,w,{},nullptr,false,2);
            if(both.size()!=left.size()+right.size() ||
               !std::equal(left.begin(),left.end(),both.begin()) ||
               !std::equal(right.begin(),right.end(),both.begin()+left.size()))return 4;
            a.swap(b);
            left.swap(right);
        }
        std::cout<<h<<"x"<<w<<" independent, "<<left.size()<<" logits per image\n";
    }
}
