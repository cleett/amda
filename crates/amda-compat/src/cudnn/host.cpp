// Test the same indexing and gate functions without a GPU.
#define HOST
#include "kernels.cu"
#include <cassert>
#include <initializer_list>
#include <cmath>

static void conv(int op,float *x,float *w,float *y,unsigned n) {
    // Two depthwise groups, width 5, kernel 3, padding 1, stride 2.
    for(index1=0;index1<n+1;index1++)
        convolution(x,w,y,nullptr,nullptr,n,0,op,1,2,2,2,
                    1,1,5,1,1,3,1,1,3,
                    10,5,5,5,1,3,3,3,3,1,6,3,3,3,1,
                    1,1,2,1,1,1,0,0,1,0,1,1,0);
}
int main() {
    float x[]={1,2,3,4,5,6,7,8,9,10}, w[]={1,2,3,-1,2,-3}, y[6];
    conv(0,x,w,y,6);
    float dy[]={1,2,-3,4,-5,6},dx[10],dw[6];
    conv(1,x,dw,dy,6);
    conv(2,dx,w,dy,10);
    float rx[10]={},rw[6]={};
    for(int k=0;k<6;k++){
        float value=0;
        for(int s=0;s<3;s++){
            int i=2*(k%3)+s-1,j=k/3*3+s;
            if(i<0 || i>=5) continue;
            i+=k/3*5;
            value+=x[i]*w[j];
            rx[i]+=w[j]*dy[k];
            rw[j]+=x[i]*dy[k];
        }
        assert(y[k]==value);
    }
    for(int i=0;i<10;i++) assert(rx[i]==dx[i]);
    for(int i=0;i<6;i++) assert(rw[i]==dw[i]);
    // im2col times the weights and its adjoint give the same results for one group.
    for(int last:{0,1}) {
        float a[2*2*4*5],col[2*3*4*3*2],b[2*4*5],e[2*4*5]={};
        for(int i=0;i<80;i++) a[i]=i*i%17-5.f;
        int xc=last?1:20,xh=last?10:5,xw=last?2:1;
        // Rows 4 to 11 of two images with 2 x 3 outputs. Kernel 2 x 3, stride 2, padding 0,1.
        for(index1=0;index1<17;index1++)
            im2col(a,col,16,0,last,0,4,8,2,1,4,5,1,2,3,1,2,3,40,xc,0,xh,xw,1,2,2,1,1,1,0,0,1);
        for(int q=0;q<8;q++) for(int c=0;c<2;c++) for(int f=0;f<6;f++) {
            int n=(4+q)/6,o=(4+q)%6,v=o/3*2+f/3,j=o%3*2+f%3-1;
            float z=j<0 || j>4?0:a[n*40+c*xc+v*xh+j*xw];
            assert(col[last?(q*6+f)*2+c:(c*6+f)*8+q]==z);
        }
        // Fold rows 0 to 3 and 4 to 5 of one image.
        for(int part=0;part<2;part++) {
            int row0=part*4,rows=part?2:4;
            for(int q=0;q<rows;q++) for(int c=0;c<2;c++) for(int f=0;f<6;f++) {
                int o=row0+q,v=o/3*2+f/3,j=o%3*2+f%3-1;
                float z=o*7+c*3+f+1;
                col[last?(q*6+f)*2+c:(c*6+f)*rows+q]=z;
                if(j>=0 && j<5) e[c*xc+v*xh+j*xw]+=z;
            }
            for(index1=0;index1<41;index1++)
                fold(b,col,40,0,last,part,row0,rows,2,1,4,5,1,2,3,1,2,3,40,xc,0,xh,xw,1,2,2,1,1,1,0,0,1);
        }
        for(int i=0;i<40;i++) assert(b[i]==e[i]);
    }
    float in[]={0,0,1,0},rec[]={0,0,0,0},bias[8]={};
    for(int gates:{3,4}){
        float h=0.25f,c=0.5f,out=0;
        index1=0;
        recurrent(in,rec,bias,&h,&c,&out,1,0,1,gates,1,0);
        double v=0.5*std::tanh(1.);
        double expected=gates==3?0.125+v:0.5*std::tanh(0.25+v);
        assert(out==h && std::abs(h-expected)<1e-6);
    }
    // Two channels, two batches of three pixels, channels last.
    {
        float a[]={1,2,3,5,2,9,4,1,8,7,6,3},g[]={1,-1,2,1,0,3,-2,1,1,2,3,-4};
        float s[]={1.5f,2},b[]={1,-1},m[2],q[2],rm[]={1,1},rv[]={2,2},z[12],d[12],ds[2],db[2];
        for(index1=0;index1<3;index1++)
            batch_reduce(a,nullptr,m,q,rm,rv,0.25f,0,nullptr,nullptr,2,0,2,3,6,1,2,0,0,0);
        for(index1=0;index1<3;index1++)
            batch_reduce(a,g,m,q,nullptr,nullptr,0,0,ds,db,2,0,2,3,6,1,2,6,1,2);
        for(index1=0;index1<13;index1++) {
            batch_apply(a,nullptr,z,s,b,m,q,nullptr,-1,12,0,2,2,3,6,1,2,0,0,0,6,1,2);
            batch_apply(a,g,d,s,db,m,q,ds,-1,12,0,2,2,3,6,1,2,6,1,2,6,1,2);
        }
        for(int c=0;c<2;c++) {
            double e=0,w=0,sg=0,sx=0;
            for(int i=c;i<12;i+=2) e+=a[i]/6;
            for(int i=c;i<12;i+=2) w+=(a[i]-e)*(a[i]-e);
            double r=1/std::sqrt(w/6);
            assert(std::abs(m[c]-e)<1e-6 && std::abs(q[c]-r)<1e-6);
            assert(std::abs(rm[c]-(.75+.25*e))<1e-6 && std::abs(rv[c]-(1.5+.05*w))<1e-5);
            for(int i=c;i<12;i+=2) {sg+=g[i];sx+=g[i]*(a[i]-e)*r;}
            assert(std::abs(db[c]-sg)<1e-5 && std::abs(ds[c]-sx)<1e-5);
            for(int i=c;i<12;i+=2) {
                double h=(a[i]-e)*r;
                assert(std::abs(z[i]-(h*s[c]+b[c]))<1e-5);
                assert(std::abs(d[i]-s[c]*r*(g[i]-sg/6-h*sx/6))<1e-5);
            }
        }
    }
    // Fused conv_epilogue across NCHW/NHWC, FP32/FP16/BF16, z scale (including 0), bias stride/type, and ReLU.
    for(int last:{0,1}) for(int type:{0,2,9}) for(int bt:{0,2,9}) {
        const int N=2,K=3,SP=4,COUNT=N*K*SP,BS=2;
        float yf[COUNT],zf[COUNT],bf[K*BS]={},ref[COUNT];
        unsigned char yb[COUNT*4],zb[COUNT*4],bb[K*BS*4]={};
        for(int i=0;i<COUNT;i++) {
            yf[i]=float((i%7)-3)*0.5f;
            zf[i]=float((i%5)-2)*0.25f;
            store(yb,i,type,yf[i]);
            store(zb,i,type,zf[i]);
        }
        for(int k=0;k<K;k++) {
            bf[k*BS]=float(k-1)*0.5f;
            store(bb,k*BS,bt,bf[k*BS]);
        }
        for(int relu:{0,1}) for(float scale:{0.f,0.75f}) {
            unsigned char out[COUNT*4];
            for(int i=0;i<COUNT;i++) store(out,i,type,load(yb,i,type));
            conv_epilogue(out,zb,bb,COUNT,type,last,K,SP,relu,scale,BS,bt,N);
            for(int i=0;i<COUNT;i++) {
                int k=last?i%K:(i/SP)%K;
                float sum=yf[i]+(scale!=0?scale*zf[i]:0.f)+bf[k*BS];
                if(relu && sum<0) sum=0;
                store(ref,i,type,sum);
                assert(load(out,i,type)==load(ref,i,type));
            }
        }
    }
    // LDS-tiled im2col_tn matches col[q * R_k + (c*filter + f)] for FP32, FP16, and BF16.
    auto make_magic = [](unsigned d, unsigned &mul, unsigned &shift) {
        if(d <= 1u) { mul = 0u; shift = 0u; return; }
        unsigned l = 32u - unsigned(__builtin_clz(d - 1u));
        shift = l - 1u;
        unsigned long long num = (1ULL << (32u + shift)) + d - 1u;
        mul = unsigned(num / d);
    };
    for(unsigned d : {1u,2u,3u,4u,5u,7u,8u,9u,16u,17u,19u,64u,128u,320u,65535u}) {
        unsigned m, s;
        make_magic(d, m, s);
        for(unsigned x : {0u,1u,d-1u,d,d+1u,d*3u-1u,d*3u,123456u,2147483647u})
            assert(fast_div(x, m, s) == x / d);
    }
    {
        unsigned m_sp,s_sp,m_hw,s_hw,m_ow,s_ow,m_fl,s_fl,m_rs,s_rs,m_s,s_s;
        make_magic(6u,m_sp,s_sp); make_magic(6u,m_hw,s_hw); make_magic(3u,m_ow,s_ow);
        make_magic(6u,m_fl,s_fl); make_magic(6u,m_rs,s_rs); make_magic(3u,m_s,s_s);
        for(int type:{0,2,9}) {
            unsigned char a[80*4], col[8*12*4];
            for(int i=0;i<80;i++) store(a,i,type,float(i%17-5));
            im2col_tn(a,col,type,4,8,2,1,4,5,1,2,3,1,2,3,40,20,0,5,1,1,2,2,1,1,1,0,0,1,
                m_sp,s_sp,m_hw,s_hw,m_ow,s_ow,m_fl,s_fl,m_rs,s_rs,m_s,s_s);
            for(int q=0;q<8;q++) for(int c=0;c<2;c++) for(int f=0;f<6;f++) {
                int n=(4+q)/6,o=(4+q)%6,v=o/3*2+f/3,j=o%3*2+f%3-1;
                float z=j<0 || j>4?0.f:load(a,n*40+c*20+v*5+j,type);
                assert(load(col,q*12+c*6+f,type)==z);
            }
        }
    }
    for(int type:{2,9}){
        Half buf[2];
        store(buf,1,type,-1.5f);
        assert(load(buf,1,type)==-1.5f);
    }
}
