// SPDX-License-Identifier: Apache-2.0
#ifdef HOST
#define ENTRY extern "C"
#define INLINE static inline
static unsigned index1;
#define INDEX index1
#else
#define ENTRY extern "C" __attribute__((global))
#define INLINE static __attribute__((device,always_inline)) inline
#define INDEX (__nvvm_read_ptx_sreg_ctaid_x()*128u+__nvvm_read_ptx_sreg_tid_x())
#endif
using Half=unsigned short;
INLINE float load(const void *p,int i,int type) {
    if(type==0) return ((const float*)p)[i];
    Half h=((const Half*)p)[i];
    if(type==9) return __builtin_bit_cast(float,unsigned(h)<<16);
#ifdef HOST
    return __builtin_bit_cast(_Float16,h);
#else
    float f;
    asm("cvt.f32.f16 %0, %1;":"=f"(f):"h"(h));
    return f;
#endif
}
INLINE void store(void *p,int i,int type,float x) {
    if(type==0) {((float*)p)[i]=x;return;}
    Half h;
    if(type==9) {
        unsigned u=__builtin_bit_cast(unsigned,x);
        h=(u&0x7fffffff)>0x7f800000 ? 0x7fc0 : (u+32767+((u>>16)&1))>>16;
    } else {
#ifdef HOST
        h=__builtin_bit_cast(Half,(_Float16)x);
#else
        asm("cvt.rn.f16.f32 %0, %1;":"=h"(h):"f"(x));
#endif
    }
    ((Half*)p)[i]=h;
}

// Tensor dimensions and element strides are normalized to N,C,D,H,W.
// op = 0 forward, 1 filter gradient, 2 input gradient.
// Neighboring work-items follow the innermost axis of the output.
ENTRY void convolution(void *x,void *w,void *y,const void *z,const void *bias,
    unsigned count,int type,int op,int N,int C,int K,int G,
    int D,int H,int W,int T,int R,int S,int OD,int OH,int OW,
    int xn,int xc,int xd,int xh,int xw,int wk,int wc,int wt,int wr,int ws,
    int yn,int yk,int yd,int yh,int yw,int sd,int sh,int sw,
    int dd,int dh,int dw,int pd,int ph,int pw,
    int relu,float scale,int bs,int bt) {
    unsigned i=INDEX;
    if(i>=count) return;
    int cg=C/G,kg=K/G, filter=T*R*S, spatial=OD*OH*OW;
    float sum=0;
    if(op==1) {
        int f=i%filter,c=i/filter%cg,k=i/filter/cg;
        int t=f/(R*S),r=f/S%R,s=f%S;
        int base=(k/kg*cg+c)*xc;
        for(int n=0;n<N;n++)
        for(int o=0;o<spatial;o++){
            int a=o/(OW*OH),b=o/OW%OH,e=o%OW;
            int u=a*sd+t*dd-pd,v=b*sh+r*dh-ph,j=e*sw+s*dw-pw;
            if(unsigned(u)<D && unsigned(v)<H && unsigned(j)<W)
                sum+=load(x,n*xn+base+u*xd+v*xh+j*xw,type)*
                     load(y,n*yn+k*yk+a*yd+b*yh+e*yw,type);
        }
        store(w,k*wk+c*wc+t*wt+r*wr+s*ws,type,sum);
    } else if(op==2) {
        int pixels=D*H*W,n=i/pixels/C;
        int c=xc==1?i%C:i/pixels%C,p=xc==1?i/C%pixels:i%pixels;
        int j=p%W,v=p/W%H,u=p/W/H;
        for(int f=0;f<filter;f++){
            int t=f/(R*S),r=f/S%R,s=f%S;
            int a=u+pd-t*dd,b=v+ph-r*dh,e=j+pw-s*dw;
            if(a<0 || b<0 || e<0 || a%sd || b%sh || e%sw) continue;
            a/=sd; b/=sh; e/=sw;
            if(a>=OD || b>=OH || e>=OW) continue;
            for(int k=c/cg*kg;k<(c/cg+1)*kg;k++)
                sum+=load(y,n*yn+k*yk+a*yd+b*yh+e*yw,type)*
                     load(w,k*wk+c%cg*wc+t*wt+r*wr+s*ws,type);
        }
        store(x,n*xn+c*xc+u*xd+v*xh+j*xw,type,sum);
    } else {
        int n=i/spatial/K;
        int k=yk==1?i%K:i/spatial%K,o=yk==1?i/K%spatial:i%spatial;
        int a=o/(OH*OW),b=o/OW%OH,e=o%OW;
        for(int f=0;f<filter;f++){
            int t=f/(R*S),r=f/S%R,s=f%S;
            int u=a*sd+t*dd-pd,v=b*sh+r*dh-ph,j=e*sw+s*dw-pw;
            if(unsigned(u)>=D || unsigned(v)>=H || unsigned(j)>=W) continue;
            int base=n*xn+k/kg*cg*xc+u*xd+v*xh+j*xw;
            for(int c=0;c<cg;c++)
                sum+=load(x,base+c*xc,type)*load(w,k*wk+c*wc+t*wt+r*wr+s*ws,type);
        }
        int out=n*yn+k*yk+a*yd+b*yh+e*yw;
        if(z && scale!=0) sum+=scale*load(z,out,type);
        if(bias) sum+=load(bias,k*bs,bt);
        if(relu && sum<0) sum=0;
        store(y,out,type,sum);
    }
}

// Columns of all filter windows, one row per output pixel. Rows count over the batch.
// NCHW stores rows x (C,filter) in column-major order, NHWC the transpose of rows x (filter,C).
ENTRY void im2col(const void *x,void *col,unsigned count,int type,int last,int,unsigned row0,
    unsigned rows,int C,int D,int H,int W,int T,int R,int S,int OD,int OH,int OW,
    int xn,int xc,int xd,int xh,int xw,int sd,int sh,int sw,int dd,int dh,int dw,
    int pd,int ph,int pw) {
    unsigned i=INDEX;
    if(i>=count) return;
    int c=last?i%C:i/rows, q=last?i/C:i%rows, filter=T*R*S;
    unsigned o=(row0+q)%(OD*OH*OW);
    int base=(row0+q)/(OD*OH*OW)*xn+c*xc, f=0;
    int u=o/(OH*OW)*sd-pd;
    for(int t=0;t<T;t++,u+=dd) {
        int v=o/OW%OH*sh-ph;
        for(int r=0;r<R;r++,v+=dh) {
            int j=o%OW*sw-pw;
            for(int s=0;s<S;s++,j+=dw,f++) {
                bool in=unsigned(u)<unsigned(D) && unsigned(v)<unsigned(H) && unsigned(j)<unsigned(W);
                float z=in?load(x,base+u*xd+v*xh+j*xw,type):0.f;
                store(col,last?(q*filter+f)*C+c:(c*filter+f)*rows+q,type,z);
            }
        }
    }
}
// The adjoint of im2col for one image. Later row blocks add to the first one.
ENTRY void fold(void *x,const void *col,unsigned count,int type,int last,int add,unsigned row0,
    unsigned rows,int C,int D,int H,int W,int T,int R,int S,int OD,int OH,int OW,
    int,int xc,int xd,int xh,int xw,int sd,int sh,int sw,int dd,int dh,int dw,
    int pd,int ph,int pw) {
    unsigned i=INDEX;
    if(i>=count) return;
    int c=last?i%C:i/(D*H*W), p=last?i/C:i%(D*H*W), filter=T*R*S, f=0;
    int u=p/(H*W),v=p/W%H,j=p%W;
    int at=c*xc+u*xd+v*xh+j*xw;
    float sum=add?load(x,at,type):0.f;
    for(int t=0;t<T;t++) for(int r=0;r<R;r++) for(int s=0;s<S;s++,f++) {
        int a=u+pd-t*dd,b=v+ph-r*dh,e=j+pw-s*dw;
        if(a<0 || b<0 || e<0 || a%sd || b%sh || e%sw) continue;
        a/=sd; b/=sh; e/=sw;
        unsigned q=(a*OH+b)*OW+e-row0;
        if(a>=OD || b>=OH || e>=OW || q>=rows) continue;
        sum+=load(col,last?(q*filter+f)*C+c:(c*filter+f)*rows+q,type);
    }
    store(x,at,type,sum);
}
// Rows of an NCHW batch as one column-major rows x channels matrix.
ENTRY void batch_rows(const void *y,void *out,unsigned count,int type,unsigned row0,unsigned rows,
    int spatial,int yn,int yk) {
    unsigned i=INDEX;
    if(i>=count) return;
    int k=i/rows,q=row0+i%rows;
    store(out,i,type,load(y,q/spatial*yn+k*yk+q%spatial,type));
}
// Fused forward convolution epilogue for dense NCHW (last == 0) or NHWC (last == 1) outputs.
ENTRY void conv_epilogue(void *y,const void *z,const void *bias,
    unsigned count,int type,int last,int K,int spatial,
    int relu,float scale,int bs,int bt) {
    unsigned i=INDEX;
    if(i>=count) return;
    int k=last?int(i%unsigned(K)):int((i/unsigned(spatial))%unsigned(K));
    float sum=load(y,i,type);
    if(z && scale!=0) sum+=scale*load(z,i,type);
    if(bias) sum+=load(bias,k*bs,bt);
    if(relu && sum<0) sum=0;
    store(y,i,type,sum);
}

INLINE float sigmoid(float x) {
    float a=-1.4426950408889634f*x;
#ifdef HOST
    float b=__builtin_exp2f(a);
#else
    float b;
    asm("ex2.approx.f32 %0, %1;":"=f"(b):"f"(a));
#endif
    return 1.f/(1.f+b);
}
INLINE float activation(float x) {return 2.f*sigmoid(2.f*x)-1.f;}

ENTRY void recurrent(const void *in,const void *rec,const void *bias,void *h,void *c,
                     void *y,unsigned count,int type,int H,int gates,int pitch,int project) {
    unsigned i=INDEX;
    if(i>=count) return;
    int j=i%H,b=i/H,off=b*gates*H+j;
    float a=load(in,off,type)+load(bias,j,type);
    float u=load(rec,off,type)+load(bias,gates*H+j,type);
    float v=load(in,off+H,type)+load(bias,H+j,type);
    float w=load(rec,off+H,type)+load(bias,(gates+1)*H+j,type);
    float f=sigmoid(v+w);
    float g=load(in,off+2*H,type)+load(bias,2*H+j,type);
    float r=load(rec,off+2*H,type)+load(bias,(gates+2)*H+j,type);
    float value;
    if(gates==4) {
        float cell=f*load(c,i,type)+sigmoid(a+u)*activation(g+r);
        store(c,i,type,cell);
        float o=load(in,off+3*H,type)+load(bias,3*H+j,type)
              +load(rec,off+3*H,type)+load(bias,7*H+j,type);
        value=sigmoid(o)*activation(cell);
    } else {
        float candidate=activation(g+sigmoid(a+u)*r);
        value=candidate+f*(load(h,i,type)-candidate);
    }
    store(h,i,type,value);
    if(!project) store(y,b*pitch+j,type,value);
}
ENTRY void copy_state(const void *src,void *dst,unsigned count,int type,int width,int pitch) {
    unsigned i=INDEX;
    if(i<count) store(dst,i/width*pitch+i%width,type,src?load(src,i,type):0.f);
}

// Batch normalization. One work-group reduces one channel, N batches of S pixels.
// Without dy it writes the batch statistics, else the sums for the gradients.
#ifdef HOST
#define LANES 1u
#define GROUP index1
#define LANE 0u
INLINE void total(float *) {}
#else
#define LANES 128u
#define GROUP __nvvm_read_ptx_sreg_ctaid_x()
#define LANE __nvvm_read_ptx_sreg_tid_x()
__attribute__((shared)) static float partial[128][2];
INLINE void total(float *v) {
    unsigned i=LANE;
    for(int j=0;j<2;j++) partial[i][j]=v[j];
    asm volatile("bar.sync 0;":::"memory");
    for(unsigned step=LANES/2;step;step/=2) {
        if(i<step) for(int j=0;j<2;j++) partial[i][j]+=partial[i+step][j];
        asm volatile("bar.sync 0;":::"memory");
    }
    for(int j=0;j<2;j++) v[j]=partial[0][j];
    // The next reduction overwrites partial[0].
    asm volatile("bar.sync 0;":::"memory");
}
#endif
INLINE float inverse_root(float x) {
#ifdef HOST
    return 1.f/__builtin_sqrtf(x);
#else
    float y;
    asm("sqrt.rn.f32 %0, %1;":"=f"(y):"f"(x));
    return 1.f/y;
#endif
}
ENTRY void batch_reduce(const void *x,const void *dy,float *mean,float *istd,
    float *running_mean,float *running_var,float factor,float eps,float *dscale,float *dbias,
    unsigned C,int type,unsigned N,unsigned S,int xn,int xc,int xs,int yn,int yc,int ys) {
    unsigned c=GROUP,n=N*S;
    if(c>=C) return;
    float v[2]={0,0};
    if(dy) {
        for(unsigned i=LANE;i<n;i+=LANES) {
            float g=load(dy,i/S*yn+c*yc+i%S*ys,type);
            v[0]+=g;
            v[1]+=g*(load(x,i/S*xn+c*xc+i%S*xs,type)-mean[c])*istd[c];
        }
        total(v);
        if(LANE==0) {dbias[c]=v[0];dscale[c]=v[1];}
        return;
    }
    for(unsigned i=LANE;i<n;i+=LANES) v[0]+=load(x,i/S*xn+c*xc+i%S*xs,type);
    total(v);
    float m=v[0]/n;
    v[0]=v[1]=0;
    for(unsigned i=LANE;i<n;i+=LANES) {
        float d=load(x,i/S*xn+c*xc+i%S*xs,type)-m;
        v[0]+=d*d;
        v[1]+=d;
    }
    total(v);
    if(LANE) return;
    // The second pass also removes the rounding error of the first mean.
    float square=v[0]-v[1]*v[1]/n;
    m+=v[1]/n;
    mean[c]=m;
    istd[c]=inverse_root(square/n+eps);
    if(running_mean) {
        running_mean[c]+=factor*(m-running_mean[c]);
        running_var[c]+=factor*(square/(n>1?n-1:1)-running_var[c]);
    }
}
ENTRY void batch_apply(const void *x,const void *dy,void *out,const float *scale,const float *bias,
    const float *mean,const float *istd,const float *dscale,float eps,unsigned count,int type,
    unsigned N,unsigned C,unsigned S,int xn,int xc,int xs,int yn,int yc,int ys,
    int on,int oc,int os) {
    unsigned i=INDEX;
    if(i>=count) return;
    unsigned s=i%S,c=i/S%C,n=i/S/C;
    float r=eps<0?istd[c]:inverse_root(istd[c]+eps);
    float z=(load(x,n*xn+c*xc+s*xs,type)-mean[c])*r;
    if(dy) {
        // bias holds the sum of dy.
        float k=1.f/(float(N)*S);
        z=scale[c]*r*(load(dy,n*yn+c*yc+s*ys,type)-k*bias[c]-k*z*dscale[c]);
    } else z=z*scale[c]+bias[c];
    store(out,n*on+c*oc+s*os,type,z);
}
