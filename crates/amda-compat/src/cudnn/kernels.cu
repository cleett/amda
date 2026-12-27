// SPDX-License-Identifier: Apache-2.0
#ifdef HOST
#define ENTRY extern "C"
#define INLINE static inline
#define LB(n)
static unsigned index1;
#define INDEX index1
#else
#define ENTRY extern "C" __attribute__((global))
#define INLINE static __attribute__((device,always_inline)) inline
#define LB(n) __attribute__((launch_bounds(n)))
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
template<int TY>
INLINE float load_t(const void *p,int i) {
    if constexpr(TY==0) return ((const float*)p)[i];
    else if constexpr(TY==9) return __builtin_bit_cast(float,unsigned(((const Half*)p)[i])<<16);
    else {
        Half h=((const Half*)p)[i];
#ifdef HOST
        return __builtin_bit_cast(_Float16,h);
#else
        float f;
        asm("cvt.f32.f16 %0, %1;":"=f"(f):"h"(h));
        return f;
#endif
    }
}
template<int TY>
INLINE void store_t(void *p,int i,float x) {
    if constexpr(TY==0) ((float*)p)[i]=x;
    else if constexpr(TY==9) {
        unsigned u=__builtin_bit_cast(unsigned,x);
        ((Half*)p)[i]=(u&0x7fffffff)>0x7f800000 ? 0x7fc0 : (u+32767+((u>>16)&1))>>16;
    } else {
        Half h;
#ifdef HOST
        h=__builtin_bit_cast(Half,(_Float16)x);
#else
        asm("cvt.rn.f16.f32 %0, %1;":"=h"(h):"f"(x));
#endif
        ((Half*)p)[i]=h;
    }
}
INLINE unsigned fast_div(unsigned x,unsigned mul,unsigned shift) {
    if(mul==0u) return x;
#ifdef HOST
    return unsigned(((unsigned long long)x*(unsigned long long)mul)>>(32u+shift));
#else
    unsigned hi;
    asm("mul.hi.u32 %0, %1, %2;":"=r"(hi):"r"(x),"r"(mul));
    return hi>>shift;
#endif
}
#ifndef HOST
typedef float f4 __attribute__((ext_vector_type(4),aligned(16)));
typedef unsigned u2 __attribute__((ext_vector_type(2),aligned(8)));
#endif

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
// 3D grid: for NCHW (ceil(spatial/256), min(K,65535), min(N,65535)), block (64,1,1), 4 elems/thread.
//          for NHWC (ceil(K/256), min(spatial,65535), min(N,65535)), block (64,1,1), 4 elems/thread.
template<int TY>
INLINE float apply_epilogue_val(float sum,const void *z,const void *bias,int i,int k,int relu,float scale,int bs,int bt) {
    if(z && scale!=0.f) sum+=scale*load_t<TY>(z,i);
    if(bias) sum+=load(bias,k*bs,bt);
    if(relu && sum<0.f) sum=0.f;
    return sum;
}
#ifndef HOST
template<int TY>
INLINE void conv_epilogue_vec4(void *y,const void *z,const void *bias,int idx,int k,int relu,float scale,int bs,int bt) {
    if constexpr(TY==0) {
        f4 yv=*(const f4*)((const float*)y+idx);
        f4 zv={0.f,0.f,0.f,0.f};
        bool use_z=(z && scale!=0.f);
        if(use_z) zv=*(const f4*)((const float*)z+idx);
        float bv=bias?load(bias,k*bs,bt):0.f;
        float r0=yv.x+(use_z?scale*zv.x:0.f)+bv;
        float r1=yv.y+(use_z?scale*zv.y:0.f)+bv;
        float r2=yv.z+(use_z?scale*zv.z:0.f)+bv;
        float r3=yv.w+(use_z?scale*zv.w:0.f)+bv;
        if(relu) {
            if(r0<0.f) r0=0.f;
            if(r1<0.f) r1=0.f;
            if(r2<0.f) r2=0.f;
            if(r3<0.f) r3=0.f;
        }
        *(f4*)((float*)y+idx)=(f4){r0,r1,r2,r3};
    } else {
        u2 yv=*(const u2*)((const Half*)y+idx);
        u2 zv={0u,0u};
        bool use_z=(z && scale!=0.f);
        if(use_z) zv=*(const u2*)((const Half*)z+idx);
        float bv=bias?load(bias,k*bs,bt):0.f;
        Half yh[4]={Half(yv.x&0xffffu),Half(yv.x>>16),Half(yv.y&0xffffu),Half(yv.y>>16)};
        Half zh[4]={Half(zv.x&0xffffu),Half(zv.x>>16),Half(zv.y&0xffffu),Half(zv.y>>16)};
        Half oh[4];
        #pragma unroll
        for(int j=0;j<4;j++) {
            float v=load_t<TY>(yh,j)+(use_z?scale*load_t<TY>(zh,j):0.f)+bv;
            if(relu && v<0.f) v=0.f;
            store_t<TY>(oh,j,v);
        }
        *(u2*)((Half*)y+idx)=(u2){unsigned(oh[0])|(unsigned(oh[1])<<16),unsigned(oh[2])|(unsigned(oh[3])<<16)};
    }
}
#endif
template<int TY>
INLINE void conv_epilogue_impl(void *y,const void *z,const void *bias,
    unsigned count,int last,int K,int spatial,int N,
    int relu,float scale,int bs,int bt) {
#ifdef HOST
    for(int n=0;n<N;n++) for(int k=0;k<K;k++) for(int s=0;s<spatial;s++) {
        int i=last?(n*spatial+s)*K+k:(n*K+k)*spatial+s;
        float sum=apply_epilogue_val<TY>(load_t<TY>(y,i),z,bias,i,k,relu,scale,bs,bt);
        store_t<TY>(y,i,sum);
    }
    (void)count;
#else
    unsigned tid=__nvvm_read_ptx_sreg_tid_x();
    unsigned bx=__nvvm_read_ptx_sreg_ctaid_x();
    unsigned by=__nvvm_read_ptx_sreg_ctaid_y();
    unsigned bz=__nvvm_read_ptx_sreg_ctaid_z();
    unsigned gdy=__nvvm_read_ptx_sreg_nctaid_y();
    unsigned gdz=__nvvm_read_ptx_sreg_nctaid_z();
    unsigned vec_off=(bx*64u+tid)*4u;
    constexpr unsigned AM=TY==0?15u:7u;
    bool aligned=(((unsigned long long)y|(unsigned long long)z)&AM)==0ULL;
    (void)count;
    if(!last) {
        if(vec_off>=unsigned(spatial)) return;
        bool full=(vec_off+4u<=unsigned(spatial)) && ((unsigned(spatial)&3u)==0) && aligned;
        for(unsigned n=bz;n<unsigned(N);n+=gdz) {
            unsigned nbase=n*unsigned(K)*unsigned(spatial);
            for(unsigned k=by;k<unsigned(K);k+=gdy) {
                int base=int(nbase+k*unsigned(spatial)+vec_off);
                if(full) {
                    conv_epilogue_vec4<TY>(y,z,bias,base,int(k),relu,scale,bs,bt);
                } else {
                    float bv=bias?load(bias,int(k)*bs,bt):0.f;
                    for(unsigned j=0;j<4u && vec_off+j<unsigned(spatial);j++) {
                        int i=base+int(j);
                        float v=load_t<TY>(y,i)+(z && scale!=0.f?scale*load_t<TY>(z,i):0.f)+bv;
                        if(relu && v<0.f) v=0.f;
                        store_t<TY>(y,i,v);
                    }
                }
            }
        }
    } else {
        if(vec_off>=unsigned(K)) return;
        bool full=(vec_off+4u<=unsigned(K)) && ((unsigned(K)&3u)==0) && aligned;
        for(unsigned n=bz;n<unsigned(N);n+=gdz) {
            unsigned nbase=n*unsigned(spatial)*unsigned(K);
            for(unsigned s=by;s<unsigned(spatial);s+=gdy) {
                int base=int(nbase+s*unsigned(K)+vec_off);
                if(full && !bias) {
                    conv_epilogue_vec4<TY>(y,z,nullptr,base,0,relu,scale,bs,bt);
                } else {
                    for(unsigned j=0;j<4u && vec_off+j<unsigned(K);j++) {
                        int k=int(vec_off+j);
                        int i=base+int(j);
                        float v=apply_epilogue_val<TY>(load_t<TY>(y,i),z,bias,i,k,relu,scale,bs,bt);
                        store_t<TY>(y,i,v);
                    }
                }
            }
        }
    }
#endif
}
ENTRY LB(64) void conv_epilogue(void *y,const void *z,const void *bias,
    unsigned count,int type,int last,int K,int spatial,
    int relu,float scale,int bs,int bt,int N) {
    if(type==0) conv_epilogue_impl<0>(y,z,bias,count,last,K,spatial,N,relu,scale,bs,bt);
    else if(type==9) conv_epilogue_impl<9>(y,z,bias,count,last,K,spatial,N,relu,scale,bs,bt);
    else conv_epilogue_impl<2>(y,z,bias,count,last,K,spatial,N,relu,scale,bs,bt);
}

// LDS-tiled NCHW im2col writing transposed [R_k, rows] column-major = col[q * R_k + (c*filter + f)]
// so forward NCHW dispatches TN instead of NN. Uses raw element copies (zero fp16 conversion).
// Block: (256, 1, 1); Grid: (ceil(rows / 32), ceil(R_k / 32), 1).
template<typename T,int PAD_STRIDE>
INLINE void im2col_tn_impl(const void *x,void *col,unsigned row0,unsigned rows,
    int C,int D,int H,int W,int T_dim,int R,int S,int OD,int OH,int OW,
    int xn,int xc,int xd,int xh,int xw,int sd,int sh,int sw,int dd,int dh,int dw,
    int pd,int ph,int pw,
    unsigned m_sp,unsigned s_sp,unsigned m_hw,unsigned s_hw,unsigned m_ow,unsigned s_ow,
    unsigned m_fl,unsigned s_fl,unsigned m_rs,unsigned s_rs,unsigned m_s,unsigned s_s) {
    unsigned filter=unsigned(T_dim*R*S);
    unsigned rs_dim=unsigned(R*S);
    unsigned r_k=unsigned(C)*filter;
#ifdef HOST
    const T *xp=(const T*)x;
    T *cp=(T*)col;
    for(unsigned q=0;q<rows;q++) {
        unsigned gr=row0+q;
        unsigned n=fast_div(gr,m_sp,s_sp);
        unsigned o=gr-n*unsigned(OD*OH*OW);
        unsigned a=fast_div(o,m_hw,s_hw);
        unsigned rem_hw=o-a*unsigned(OH*OW);
        unsigned b=fast_div(rem_hw,m_ow,s_ow);
        unsigned e=rem_hw-b*unsigned(OW);
        int base=int(n)*xn;
        int u0=int(a)*sd-pd,v0=int(b)*sh-ph,j0=int(e)*sw-pw;
        for(unsigned crs=0;crs<r_k;crs++) {
            unsigned c=fast_div(crs,m_fl,s_fl);
            unsigned f=crs-c*filter;
            unsigned t=fast_div(f,m_rs,s_rs);
            unsigned rf=f-t*rs_dim;
            unsigned r=fast_div(rf,m_s,s_s);
            unsigned s=rf-r*unsigned(S);
            int u=u0+int(t)*dd,v=v0+int(r)*dh,j=j0+int(s)*dw;
            bool in=unsigned(u)<unsigned(D) && unsigned(v)<unsigned(H) && unsigned(j)<unsigned(W);
            cp[q*r_k+crs]=in?xp[base+int(c)*xc+u*xd+v*xh+j*xw]:T(0);
        }
    }
#else
    __attribute__((shared)) static T smem[32][PAD_STRIDE];
    unsigned tid=__nvvm_read_ptx_sreg_tid_x();
    unsigned q0=__nvvm_read_ptx_sreg_ctaid_x()*32u;
    unsigned k0=__nvvm_read_ptx_sreg_ctaid_y()*32u;
    unsigned tx=tid&31u;
    unsigned ty=tid>>5;
    unsigned q_ld=q0+tx;
    bool q_ok=q_ld<rows;
    int base_n=0,u0=0,v0=0,j0=0;
    if(q_ok) {
        unsigned gr=row0+q_ld;
        unsigned n=fast_div(gr,m_sp,s_sp);
        unsigned o=gr-n*unsigned(OD*OH*OW);
        unsigned a=fast_div(o,m_hw,s_hw);
        unsigned rem_hw=o-a*unsigned(OH*OW);
        unsigned b=fast_div(rem_hw,m_ow,s_ow);
        unsigned e=rem_hw-b*unsigned(OW);
        base_n=int(n)*xn;
        u0=int(a)*sd-pd;
        v0=int(b)*sh-ph;
        j0=int(e)*sw-pw;
    }
    const T *xp=(const T*)x;
    T *cp=(T*)col;
    #pragma unroll
    for(unsigned step=0;step<4u;step++) {
        unsigned kk=ty+step*8u;
        unsigned crs=k0+kk;
        T val=T(0);
        if(q_ok && crs<r_k) {
            unsigned c=fast_div(crs,m_fl,s_fl);
            unsigned f=crs-c*filter;
            unsigned t=fast_div(f,m_rs,s_rs);
            unsigned rf=f-t*rs_dim;
            unsigned r=fast_div(rf,m_s,s_s);
            unsigned s=rf-r*unsigned(S);
            int u=u0+int(t)*dd,v=v0+int(r)*dh,j=j0+int(s)*dw;
            if(unsigned(u)<unsigned(D) && unsigned(v)<unsigned(H) && unsigned(j)<unsigned(W))
                val=xp[base_n+int(c)*xc+u*xd+v*xh+j*xw];
        }
        smem[tx][kk]=val;
    }
    asm volatile("bar.sync 0;":::"memory");
    unsigned crs_st=k0+tx;
    if(crs_st<r_k) {
        #pragma unroll
        for(unsigned step=0;step<4u;step++) {
            unsigned lq=ty+step*8u;
            unsigned q_st=q0+lq;
            if(q_st<rows) cp[q_st*r_k+crs_st]=smem[lq][tx];
        }
    }
#endif
}
ENTRY LB(256) void im2col_tn(const void *x,void *col,int type,unsigned row0,unsigned rows,
    int C,int D,int H,int W,int T_dim,int R,int S,int OD,int OH,int OW,
    int xn,int xc,int xd,int xh,int xw,int sd,int sh,int sw,int dd,int dh,int dw,
    int pd,int ph,int pw,
    unsigned m_sp,unsigned s_sp,unsigned m_hw,unsigned s_hw,unsigned m_ow,unsigned s_ow,
    unsigned m_fl,unsigned s_fl,unsigned m_rs,unsigned s_rs,unsigned m_s,unsigned s_s) {
    if(type==0)
        im2col_tn_impl<float,33>(x,col,row0,rows,C,D,H,W,T_dim,R,S,OD,OH,OW,
            xn,xc,xd,xh,xw,sd,sh,sw,dd,dh,dw,pd,ph,pw,
            m_sp,s_sp,m_hw,s_hw,m_ow,s_ow,m_fl,s_fl,m_rs,s_rs,m_s,s_s);
    else
        im2col_tn_impl<Half,34>(x,col,row0,rows,C,D,H,W,T_dim,R,S,OD,OH,OW,
            xn,xc,xd,xh,xw,sd,sh,sw,dd,dh,dw,pd,ph,pw,
            m_sp,s_sp,m_hw,s_hw,m_ow,s_ow,m_fl,s_fl,m_rs,s_rs,m_s,s_s);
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
// Zero-workspace double-buffered LDS-tiled implicit GEMM for dense 2D NHWC forward conv (G == 1).
// Eliminates all inner-loop div.s32 via host magic-mul, uses contiguous ty*4/tx*4 ds_read_b128,
// XOR-swizzled bank-conflict-free smem_b writes, and template-specialized _f32/_f16/_bf16 entries.
// Block: (256, 1, 1); Grid: (ceil(N*OH*OW / 64), ceil(K / 64), 1).
template<int TY>
INLINE void conv_nhwc_igemm_impl(const void *x,const void *w,void *y,const void *z,const void *bias,
    int N,int C,int K,int H,int W,int R,int S,int OH,int OW,
    int sh,int sw,int dh,int dw,int ph,int pw,int relu,float scale,int bs,int bt,
    unsigned m_sp,unsigned s_sp,unsigned m_ow,unsigned s_ow,
    unsigned m_c,unsigned s_c,unsigned m_s,unsigned s_s) {
    __attribute__((shared,aligned(16))) static float smem_a[2][16][64];
    __attribute__((shared,aligned(16))) static float smem_b[2][16][64];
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
    unsigned n_ld=p_ok?fast_div(unsigned(p_ld),m_sp,s_sp):0u;
    unsigned o_ld=p_ok?unsigned(p_ld)-n_ld*unsigned(spatial):0u;
    unsigned oh_ld=p_ok?fast_div(o_ld,m_ow,s_ow):0u;
    unsigned ow_ld=p_ok?o_ld-oh_ld*unsigned(OW):0u;
    int ih0=int(oh_ld)*sh-ph;
    int iw0=int(ow_ld)*sw-pw;
    int x_base_n=int(n_ld)*H*W*C;
    // B tile load mapping: 64 K rows x 4 groups of 4 CRS elements = 256 threads.
    int b_row=tid>>2;
    int b_kq=tid&3;
    int b_swz=b_row^(b_kq<<3);
    int b_wk=k0+b_row;
    bool b_k_ok=b_wk<K;
    int w_row_off=b_wk*CRS;
    // Compute mapping: 16x16 threads, each owns a contiguous 4x4 micro-tile (ty*4..+3, tx*4..+3).
    int ty=tid>>4;
    int tx=tid&15;
    float acc[4][4]={};
    auto load_tile=[&](int buf,int kt) {
        #pragma unroll 1
        for(int step=0;step<4;step++) {
            int kk=a_kk+step*4;
            int crs=kt+kk;
            float xv=0.f;
            if(crs<CRS && p_ok) {
                unsigned rs=fast_div(unsigned(crs),m_c,s_c);
                int c=crs-int(rs)*C;
                unsigned r=fast_div(rs,m_s,s_s);
                int s=int(rs)-int(r)*S;
                int ih=ih0+int(r)*dh;
                int iw=iw0+s*dw;
                if(unsigned(ih)<unsigned(H) && unsigned(iw)<unsigned(W))
                    xv=load_t<TY>(x,x_base_n+(ih*W+iw)*C+c);
            }
            smem_a[buf][kk][a_p]=xv;
        }
        int b_k0=kt+b_kq*4;
        #pragma unroll 1
        for(int step=0;step<4;step++) {
            int crs=b_k0+step;
            float wv=(b_k_ok && crs<CRS)?load_t<TY>(w,w_row_off+crs):0.f;
            smem_b[buf][b_kq*4+step][b_swz]=wv;
        }
    };
    int buf=0;
    if(CRS>0) {
        load_tile(0,0);
        asm volatile("bar.sync 0;":::"memory");
    }
    for(int kt=0;kt<CRS;kt+=16) {
        int nxt=kt+16;
        if(nxt<CRS) load_tile(buf^1,nxt);
        #pragma unroll 1
        for(int kk=0;kk<16;kk++) {
            f4 av=*(const f4*)&smem_a[buf][kk][ty*4];
            f4 bv=*(const f4*)&smem_b[buf][kk][(tx*4)^((kk>>2)<<3)];
            acc[0][0]+=av.x*bv.x; acc[0][1]+=av.x*bv.y; acc[0][2]+=av.x*bv.z; acc[0][3]+=av.x*bv.w;
            acc[1][0]+=av.y*bv.x; acc[1][1]+=av.y*bv.y; acc[1][2]+=av.y*bv.z; acc[1][3]+=av.y*bv.w;
            acc[2][0]+=av.z*bv.x; acc[2][1]+=av.z*bv.y; acc[2][2]+=av.z*bv.z; acc[2][3]+=av.z*bv.w;
            acc[3][0]+=av.w*bv.x; acc[3][1]+=av.w*bv.y; acc[3][2]+=av.w*bv.z; acc[3][3]+=av.w*bv.w;
        }
        if(nxt<CRS) {
            asm volatile("bar.sync 0;":::"memory");
            buf^=1;
        }
    }
    float bvals[4];
    #pragma unroll
    for(int j=0;j<4;j++) {
        int n_idx=k0+tx*4+j;
        bvals[j]=(bias && n_idx<K)?load(bias,n_idx*bs,bt):0.f;
    }
    #pragma unroll
    for(int i=0;i<4;i++) {
        int m_idx=p0+ty*4+i;
        if(m_idx>=M) continue;
        #pragma unroll
        for(int j=0;j<4;j++) {
            int n_idx=k0+tx*4+j;
            if(n_idx>=K) continue;
            int out_idx=m_idx*K+n_idx;
            float v=acc[i][j];
            if(z && scale!=0.f) v+=scale*load_t<TY>(z,out_idx);
            if(bias) v+=bvals[j];
            if(relu && v<0.f) v=0.f;
            store_t<TY>(y,out_idx,v);
        }
    }
}
ENTRY LB(256) void conv_nhwc_igemm_f32(const void *x,const void *w,void *y,const void *z,const void *bias,
    int N,int C,int K,int H,int W,int R,int S,int OH,int OW,
    int sh,int sw,int dh,int dw,int ph,int pw,int relu,float scale,int bs,int bt,
    unsigned m_sp,unsigned s_sp,unsigned m_ow,unsigned s_ow,
    unsigned m_c,unsigned s_c,unsigned m_s,unsigned s_s) {
    conv_nhwc_igemm_impl<0>(x,w,y,z,bias,N,C,K,H,W,R,S,OH,OW,sh,sw,dh,dw,ph,pw,relu,scale,bs,bt,
        m_sp,s_sp,m_ow,s_ow,m_c,s_c,m_s,s_s);
}
ENTRY LB(256) void conv_nhwc_igemm_f16(const void *x,const void *w,void *y,const void *z,const void *bias,
    int N,int C,int K,int H,int W,int R,int S,int OH,int OW,
    int sh,int sw,int dh,int dw,int ph,int pw,int relu,float scale,int bs,int bt,
    unsigned m_sp,unsigned s_sp,unsigned m_ow,unsigned s_ow,
    unsigned m_c,unsigned s_c,unsigned m_s,unsigned s_s) {
    conv_nhwc_igemm_impl<2>(x,w,y,z,bias,N,C,K,H,W,R,S,OH,OW,sh,sw,dh,dw,ph,pw,relu,scale,bs,bt,
        m_sp,s_sp,m_ow,s_ow,m_c,s_c,m_s,s_s);
}
ENTRY LB(256) void conv_nhwc_igemm_bf16(const void *x,const void *w,void *y,const void *z,const void *bias,
    int N,int C,int K,int H,int W,int R,int S,int OH,int OW,
    int sh,int sw,int dh,int dw,int ph,int pw,int relu,float scale,int bs,int bt,
    unsigned m_sp,unsigned s_sp,unsigned m_ow,unsigned s_ow,
    unsigned m_c,unsigned s_c,unsigned m_s,unsigned s_s) {
    conv_nhwc_igemm_impl<9>(x,w,y,z,bias,N,C,K,H,W,R,S,OH,OW,sh,sw,dh,dw,ph,pw,relu,scale,bs,bt,
        m_sp,s_sp,m_ow,s_ow,m_c,s_c,m_s,s_s);
}

// Zero-workspace double-buffered LDS-tiled direct 3x3 stride-1 dilation-1 pad-1 NCHW forward conv.
// Uses 8x8 spatial tile (64 threads/WG), bank-conflict-free split core[10][8] + halo[10][2],
// uniform register-cached weights (0 B smem_w), zero divmod loops, and _f32/_f16/_bf16 templates.
// KG_TILE=4 launches 256 WGs for 128x128 (84% CU fill on 304 CUs, 0% wasted acc).
// Grid: (ceil(H/8)*ceil(W/8), ceil((K/G)/KG_TILE), N*G); Block: (64, 1, 1).
template<int TY,int KG_TILE>
INLINE void conv_nchw_direct_3x3_impl(const void *x,const void *w,void *y,const void *z,const void *bias,
    int N,int C,int K,int G,int cg,int kg,int H,int W,int relu,float scale,int bs,int bt,
    unsigned m_wt,unsigned s_wt,unsigned m_g,unsigned s_g) {
    __attribute__((shared)) static float smem_core[2][4][10][8];
    __attribute__((shared)) static float smem_halo[2][4][10][2];
    int tid=__nvvm_read_ptx_sreg_tid_x();
    int bx=__nvvm_read_ptx_sreg_ctaid_x();
    int by=__nvvm_read_ptx_sreg_ctaid_y();
    int bz=__nvvm_read_ptx_sreg_ctaid_z();
    (void)N;
    int wtiles=(W+7)>>3;
    unsigned ty_tile=fast_div(unsigned(bx),m_wt,s_wt);
    int tx_tile=bx-int(ty_tile)*wtiles;
    int h0=int(ty_tile)<<3;
    int w0=tx_tile<<3;
    int k0_loc=by*KG_TILE;
    unsigned n=fast_div(unsigned(bz),m_g,s_g);
    int g=bz-int(n)*G;
    int HW=H*W;
    int x_ng_off=(int(n)*C+g*cg)*HW;
    int ty=tid>>3;
    int tx=tid&7;
    int ih_c=h0+ty-1;
    int iw_c=w0+tx-1;
    int ih_b=ih_c+8;
    int iw_r=iw_c+8;
    bool ih_c_ok=unsigned(ih_c)<unsigned(H);
    bool iw_c_ok=unsigned(iw_c)<unsigned(W);
    bool ih_b_ok=unsigned(ih_b)<unsigned(H);
    bool iw_r_ok=unsigned(iw_r)<unsigned(W);
    auto load_x_slab=[&](int buf,int c0) {
        #pragma unroll
        for(int cc=0;cc<4;cc++) {
            int c_idx=c0+cc;
            if(c_idx<cg) {
                int xcb=x_ng_off+c_idx*HW;
                smem_core[buf][cc][ty][tx]=(ih_c_ok && iw_c_ok)?load_t<TY>(x,xcb+ih_c*W+iw_c):0.f;
                if(ty<2) smem_core[buf][cc][ty+8][tx]=(ih_b_ok && iw_c_ok)?load_t<TY>(x,xcb+ih_b*W+iw_c):0.f;
                if(tx<2) smem_halo[buf][cc][ty][tx]=(ih_c_ok && iw_r_ok)?load_t<TY>(x,xcb+ih_c*W+iw_r):0.f;
                if(ty<2 && tx<2) smem_halo[buf][cc][ty+8][tx]=(ih_b_ok && iw_r_ok)?load_t<TY>(x,xcb+ih_b*W+iw_r):0.f;
            } else {
                smem_core[buf][cc][ty][tx]=0.f;
                if(ty<2) smem_core[buf][cc][ty+8][tx]=0.f;
                if(tx<2) smem_halo[buf][cc][ty][tx]=0.f;
                if(ty<2 && tx<2) smem_halo[buf][cc][ty+8][tx]=0.f;
            }
        }
    };
    float acc[KG_TILE]={};
    int buf=0;
    if(cg>0) {
        load_x_slab(0,0);
        asm volatile("bar.sync 0;":::"memory");
    }
    for(int c0=0;c0<cg;c0+=4) {
        int nxt=c0+4;
        if(nxt<cg) load_x_slab(buf^1,nxt);
        #pragma unroll
        for(int cc=0;cc<4;cc++) {
            int c_idx=c0+cc;
            if(c_idx>=cg) break;
            float xv[3][3];
            #pragma unroll
            for(int r=0;r<3;r++) {
                int ly=ty+r;
                xv[r][0]=smem_core[buf][cc][ly][tx];
                xv[r][1]=(tx<7)?smem_core[buf][cc][ly][tx+1]:smem_halo[buf][cc][ly][0];
                xv[r][2]=(tx<6)?smem_core[buf][cc][ly][tx+2]:smem_halo[buf][cc][ly][tx-6];
            }
            #pragma unroll
            for(int kk=0;kk<KG_TILE;kk++) {
                int k_loc=k0_loc+kk;
                if(k_loc>=kg) break;
                int wb=((g*kg+k_loc)*cg+c_idx)*9;
                float s=acc[kk];
                #pragma unroll
                for(int r=0;r<3;r++)
                    #pragma unroll
                    for(int sx=0;sx<3;sx++)
                        s+=xv[r][sx]*load_t<TY>(w,wb+r*3+sx);
                acc[kk]=s;
            }
        }
        if(nxt<cg) {
            asm volatile("bar.sync 0;":::"memory");
            buf^=1;
        }
    }
    int oh=h0+ty;
    int ow=w0+tx;
    if(oh<H && ow<W) {
        int pix=oh*W+ow;
        #pragma unroll
        for(int kk=0;kk<KG_TILE;kk++) {
            int k_loc=k0_loc+kk;
            if(k_loc>=kg) break;
            int k_glob=g*kg+k_loc;
            int out_idx=(int(n)*K+k_glob)*HW+pix;
            float v=acc[kk];
            if(z && scale!=0.f) v+=scale*load_t<TY>(z,out_idx);
            if(bias) v+=load(bias,k_glob*bs,bt);
            if(relu && v<0.f) v=0.f;
            store_t<TY>(y,out_idx,v);
        }
    }
}
ENTRY LB(64) void conv_nchw_direct_3x3_kg4_f32(const void *x,const void *w,void *y,const void *z,const void *bias,
    int N,int C,int K,int G,int cg,int kg,int H,int W,int relu,float scale,int bs,int bt,
    unsigned m_wt,unsigned s_wt,unsigned m_g,unsigned s_g) {
    conv_nchw_direct_3x3_impl<0,4>(x,w,y,z,bias,N,C,K,G,cg,kg,H,W,relu,scale,bs,bt,m_wt,s_wt,m_g,s_g);
}
ENTRY LB(64) void conv_nchw_direct_3x3_kg4_f16(const void *x,const void *w,void *y,const void *z,const void *bias,
    int N,int C,int K,int G,int cg,int kg,int H,int W,int relu,float scale,int bs,int bt,
    unsigned m_wt,unsigned s_wt,unsigned m_g,unsigned s_g) {
    conv_nchw_direct_3x3_impl<2,4>(x,w,y,z,bias,N,C,K,G,cg,kg,H,W,relu,scale,bs,bt,m_wt,s_wt,m_g,s_g);
}
ENTRY LB(64) void conv_nchw_direct_3x3_kg4_bf16(const void *x,const void *w,void *y,const void *z,const void *bias,
    int N,int C,int K,int G,int cg,int kg,int H,int W,int relu,float scale,int bs,int bt,
    unsigned m_wt,unsigned s_wt,unsigned m_g,unsigned s_g) {
    conv_nchw_direct_3x3_impl<9,4>(x,w,y,z,bias,N,C,K,G,cg,kg,H,W,relu,scale,bs,bt,m_wt,s_wt,m_g,s_g);
}
ENTRY LB(64) void conv_nchw_direct_3x3_f32(const void *x,const void *w,void *y,const void *z,const void *bias,
    int N,int C,int K,int G,int cg,int kg,int H,int W,int relu,float scale,int bs,int bt,
    unsigned m_wt,unsigned s_wt,unsigned m_g,unsigned s_g) {
    conv_nchw_direct_3x3_impl<0,8>(x,w,y,z,bias,N,C,K,G,cg,kg,H,W,relu,scale,bs,bt,m_wt,s_wt,m_g,s_g);
}
ENTRY LB(64) void conv_nchw_direct_3x3_f16(const void *x,const void *w,void *y,const void *z,const void *bias,
    int N,int C,int K,int G,int cg,int kg,int H,int W,int relu,float scale,int bs,int bt,
    unsigned m_wt,unsigned s_wt,unsigned m_g,unsigned s_g) {
    conv_nchw_direct_3x3_impl<2,8>(x,w,y,z,bias,N,C,K,G,cg,kg,H,W,relu,scale,bs,bt,m_wt,s_wt,m_g,s_g);
}
ENTRY LB(64) void conv_nchw_direct_3x3_bf16(const void *x,const void *w,void *y,const void *z,const void *bias,
    int N,int C,int K,int G,int cg,int kg,int H,int W,int relu,float scale,int bs,int bt,
    unsigned m_wt,unsigned s_wt,unsigned m_g,unsigned s_g) {
    conv_nchw_direct_3x3_impl<9,8>(x,w,y,z,bias,N,C,K,G,cg,kg,H,W,relu,scale,bs,bt,m_wt,s_wt,m_g,s_g);
}
#endif
