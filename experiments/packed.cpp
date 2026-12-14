// CPU-only 64-wide binary residual block. All input floats must be finite.
#include <cstdint>
extern "C" void packed_step64(float* z, const uint64_t* w, const int64_t* route, int n) {
    for(int i=0;i<n;++i) {
        float* row=z+64*i;
        uint64_t x=0;
        for(int k=0;k<64;++k) x|=uint64_t(row[k]>=0.f)<<k;
        const uint64_t* weight=w+64*route[i];
        for(int j=0;j<64;++j) {
            int dot=64-2*__builtin_popcountll(x^weight[j]);
            row[j]+=0.03125f*float(dot);
        }
    }
}
