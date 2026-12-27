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

#ifndef HOST
// Zero-workspace LDS-tiled implicit GEMM for dense 2D NHWC forward convolution (G == 1).
// Block: (256, 1, 1); Grid: (ceil(N*OH*OW / 64), ceil(K / 64), 1).
ENTRY void conv_nhwc_igemm(const void *x,const void *w,void *y,const void *z,const void *bias,
    int type,int N,int C,int K,int H,int W,int R,int S,int OH,int OW,
    int sh,int sw,int dh,int dw,int ph,int pw,int relu,float scale,int bs,int bt) {
    __attribute__((shared)) static float smem_a[16][65];
    __attribute__((shared)) static float smem_b[16][65];
    int tid=__nvvm_read_ptx_sreg_tid_x();
    int p0=__nvvm_read_ptx_sreg_ctaid_x()*64;
    int k0=__nvvm_read_ptx_sreg_ctaid_y()*64;
    int spatial=OH*OW;
    int M=N*spatial;
    int CRS=C*R*S;
    int a_p=tid&63;
    int a_kk=tid>>6;
    int p_ld=p0+a_p;
    bool p_ok=p_ld<M;
    int n_ld=p_ok?p_ld/spatial:0;
    int o_ld=p_ok?p_ld-n_ld*spatial:0;
    int oh_ld=o_ld/OW;
    int ow_ld=o_ld-oh_ld*OW;
    int ih0=oh_ld*sh-ph;
    int iw0=ow_ld*sw-pw;
    int x_base_n=n_ld*H*W*C;
    int b_k=tid>>4;
    int b_kk=tid&15;
    int ty=tid>>4;
    int tx=tid&15;
    float acc[4][4]={};
    for(int kt=0;kt<CRS;kt+=16) {
        #pragma unroll
        for(int step=0;step<4;step++) {
            int kk=a_kk+step*4;
            int crs=kt+kk;
            float xv=0.f;
            if(crs<CRS && p_ok) {
                int rs=crs/C;
                int c=crs-rs*C;
                int r=rs/S;
                int s=rs-r*S;
                int ih=ih0+r*dh;
                int iw=iw0+s*dw;
                if(unsigned(ih)<unsigned(H) && unsigned(iw)<unsigned(W))
                    xv=load(x,x_base_n+(ih*W+iw)*C+c,type);
            }
            smem_a[kk][a_p]=xv;
        }
        #pragma unroll
        for(int step=0;step<4;step++) {
            int lk=b_k+step*16;
            int wk=k0+lk;
            int crs=kt+b_kk;
            float wv=(wk<K && crs<CRS)?load(w,wk*CRS+crs,type):0.f;
            smem_b[b_kk][lk]=wv;
        }
        asm volatile("bar.sync 0;":::"memory");
        #pragma unroll
        for(int kk=0;kk<16;kk++) {
            float ar[4],br[4];
            #pragma unroll
            for(int i=0;i<4;i++) ar[i]=smem_a[kk][ty+i*16];
            #pragma unroll
            for(int j=0;j<4;j++) br[j]=smem_b[kk][tx+j*16];
            #pragma unroll
            for(int i=0;i<4;i++)
                #pragma unroll
                for(int j=0;j<4;j++)
                    acc[i][j]+=ar[i]*br[j];
        }
        asm volatile("bar.sync 0;":::"memory");
    }
    #pragma unroll
    for(int i=0;i<4;i++) {
        int m_idx=p0+ty+i*16;
        if(m_idx>=M) continue;
        #pragma unroll
        for(int j=0;j<4;j++) {
            int n_idx=k0+tx+j*16;
            if(n_idx>=K) continue;
            int out_idx=m_idx*K+n_idx;
            float v=acc[i][j];
            if(z && scale!=0.f) v+=scale*load(z,out_idx,type);
            if(bias) v+=load(bias,n_idx*bs,bt);
            if(relu && v<0.f) v=0.f;
            store(y,out_idx,type,v);
        }
    }
}

// Zero-workspace LDS-tiled direct 3x3 stride-1 dilation-1 pad-1 NCHW forward conv (any G >= 1).
// Block: (256, 1, 1); Grid: (ceil(H/16)*ceil(W/16), ceil((K/G)/8), N*G).
ENTRY void conv_nchw_direct_3x3(const void *x,const void *w,void *y,const void *z,const void *bias,
    int type,int N,int C,int K,int G,int H,int W,int relu,float scale,int bs,int bt) {
    __attribute__((shared)) static float smem_x[4][18][18];
    __attribute__((shared)) static float smem_w[8][4][9];
    int tid=__nvvm_read_ptx_sreg_tid_x();
    int bx=__nvvm_read_ptx_sreg_ctaid_x();
    int by=__nvvm_read_ptx_sreg_ctaid_y();
    int bz=__nvvm_read_ptx_sreg_ctaid_z();
    int cg=C/G,kg=K/G;
    int wtiles=(W+15)>>4;
    int ty_tile=bx/wtiles;
    int tx_tile=bx-ty_tile*wtiles;
    int h0=ty_tile<<4;
    int w0=tx_tile<<4;
    int k0_loc=by<<3;
    int n=bz/G;
    int g=bz-n*G;
    int HW=H*W;
    int x_ng_off=(n*C+g*cg)*HW;
    int ty=tid>>4;
    int tx=tid&15;
    float acc[8]={};
    for(int c0=0;c0<cg;c0+=4) {
        for(int idx=tid;idx<1296;idx+=256) {
            int cc=idx/324;
            int rem=idx-cc*324;
            int ly=rem/18;
            int lx=rem-ly*18;
            int c_idx=c0+cc;
            int ih=h0+ly-1;
            int iw=w0+lx-1;
            float xv=(c_idx<cg && unsigned(ih)<unsigned(H) && unsigned(iw)<unsigned(W))
                ? load(x,x_ng_off+c_idx*HW+ih*W+iw,type) : 0.f;
            smem_x[cc][ly][lx]=xv;
        }
        for(int idx=tid;idx<288;idx+=256) {
            int kk=idx/36;
            int rem=idx-kk*36;
            int cc=rem/9;
            int f=rem-cc*9;
            int k_loc=k0_loc+kk;
            int c_idx=c0+cc;
            float wv=(k_loc<kg && c_idx<cg)
                ? load(w,((g*kg+k_loc)*cg+c_idx)*9+f,type) : 0.f;
            smem_w[kk][cc][f]=wv;
        }
        asm volatile("bar.sync 0;":::"memory");
        #pragma unroll
        for(int cc=0;cc<4;cc++) {
            #pragma unroll
            for(int r=0;r<3;r++) {
                #pragma unroll
                for(int s=0;s<3;s++) {
                    float xv=smem_x[cc][ty+r][tx+s];
                    int f=r*3+s;
                    #pragma unroll
                    for(int kk=0;kk<8;kk++)
                        acc[kk]+=xv*smem_w[kk][cc][f];
                }
            }
        }
        asm volatile("bar.sync 0;":::"memory");
    }
    int oh=h0+ty;
    int ow=w0+tx;
    if(oh<H && ow<W) {
        int pix=oh*W+ow;
        #pragma unroll
        for(int kk=0;kk<8;kk++) {
            int k_loc=k0_loc+kk;
            if(k_loc>=kg) break;
            int k_glob=g*kg+k_loc;
            int out_idx=(n*K+k_glob)*HW+pix;
            float v=acc[kk];
            if(z && scale!=0.f) v+=scale*load(z,out_idx,type);
            if(bias) v+=load(bias,k_glob*bs,bt);
            if(relu && v<0.f) v=0.f;
            store(y,out_idx,type,v);
        }
    }
}
#endif
