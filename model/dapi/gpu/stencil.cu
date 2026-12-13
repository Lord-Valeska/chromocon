static constexpr double INV_SQRT2 = 0.7071067811865475244;
static constexpr double INV_SQRT_2PI = 0.39894228040143267794;
static constexpr double Q = 8.0;

__device__ double phi(double t, double sigma) {
    double u = t / sigma;
    return exp(-0.5 * u * u) * (INV_SQRT_2PI / sigma);
}

__device__ double ndtr_diff(double hi, double lo) {
    if (lo >= 0.0) return 0.5 * (erfc(lo * INV_SQRT2) - erfc(hi * INV_SQRT2));
    if (hi <= 0.0) return 0.5 * (erfc(-hi * INV_SQRT2) - erfc(-lo * INV_SQRT2));
    return 0.5 * erfc(-hi * INV_SQRT2) - 0.5 * erfc(-lo * INV_SQRT2);
}

__device__ double pixel_mass(int index, double center, double sigma) {
    double hi = (static_cast<double>(index) + 0.5 - center) / sigma;
    double lo = (static_cast<double>(index) - 0.5 - center) / sigma;
    return ndtr_diff(hi, lo);
}

__device__ void taper(double d, double& a, double& ap) {
    if (d <= 6.0) { a = 1.0; ap = 0.0; return; }
    if (d >= 8.0) { a = 0.0; ap = 0.0; return; }
    double t = (d - 6.0) * 0.5;
    double u = 1.0 - t;
    a = u * u * u * (1.0 + 3.0 * t + 6.0 * t * t);
    ap = -15.0 * t * t * u * u;
}

__device__ void lateral(int index, double center, double sigma, double& G, double& dG) {
    double delta = static_cast<double>(index) - center;
    double W = pixel_mass(index, center, sigma);
    double dW = phi(delta - 0.5, sigma) - phi(delta + 0.5, sigma);
    double dist = fmax(fabs(delta) - 0.5, 0.0);
    double a, ap;
    taper(dist / sigma, a, ap);
    double da = 0.0;
    if (fabs(delta) > 0.5) {
        double sgn = (delta > 0.0) - (delta < 0.0);
        da = ap * (-sgn / sigma);
    }
    G = W * a;
    dG = dW * a + W * da;
}

__device__ void axial(int index, double center, double sigma, double& Z, double& dZ) {
    double delta = static_cast<double>(index) - center;
    double p = phi(delta, sigma);
    double dp = delta * p / (sigma * sigma);
    double a, ap;
    taper(fabs(delta) / sigma, a, ap);
    double da = 0.0;
    if (delta != 0.0) {
        double sgn = (delta > 0.0) - (delta < 0.0);
        da = ap * (-sgn / sigma);
    }
    Z = p * a;
    dZ = dp * a + p * da;
}

// One block per quadrature node. Mode 0: forward; 1: JVP; 2: VJP.
// Shared memory: 2*(capz+2*capxy) factors + 3*128 reduction doubles.
extern "C" __global__ void stencil(const double* pos,const double* w,const double* tangent,
 const double* residual, double* grid,double* grad,int n,double sx,double sz,
 int k0,int i0,int j0,int nk,int ni,int nj,int capz,int capxy,int mode) {
 int p=blockIdx.x,t=threadIdx.x; if(p>=n || !(w[p]>0)) return;
 double z=pos[3LL*p],r=pos[3LL*p+1],c=pos[3LL*p+2];
 int kl=max(k0,(int)ceil(z-8*sz)),kh=min(k0+nk-1,(int)floor(z+8*sz));
 int il=max(i0,(int)ceil(r-8*sx-.5)),ih=min(i0+ni-1,(int)floor(r+8*sx+.5));
 int jl=max(j0,(int)ceil(c-8*sx-.5)),jh=min(j0+nj-1,(int)floor(c+8*sx+.5));
 int nz=kh-kl+1,nr=ih-il+1,nc=jh-jl+1;
 if(nz<=0||nr<=0||nc<=0) return;
 extern __shared__ double sh[];
 double *Z=sh,*dZ=Z+capz,*R=dZ+capz,*dR=R+capxy,*C=dR+capxy,*dC=C+capxy;
 double *a=dC+capxy,*b=a+blockDim.x,*e=b+blockDim.x;
 for(int k=t;k<nz;k+=blockDim.x) axial(kl+k,z,sz,Z[k],dZ[k]);
 for(int i=t;i<nr;i+=blockDim.x) lateral(il+i,r,sx,R[i],dR[i]);
 for(int j=t;j<nc;j+=blockDim.x) lateral(jl+j,c,sx,C[j],dC[j]);
 __syncthreads(); double az=0,ar=0,ac=0;
 for(int v=t;v<nz*nr*nc;v+=blockDim.x){
   int j=v%nc,i=(v/nc)%nr,k=v/(nc*nr);
   long long ix=((long long)(kl+k-k0)*ni+il+i-i0)*nj+jl+j-j0;
   double g0=w[p]*Z[k]*R[i]*C[j];
   if(mode==0){if(g0!=0) atomicAdd(grid+ix,g0);}
   else {double gz=w[p]*dZ[k]*R[i]*C[j],gr=w[p]*Z[k]*dR[i]*C[j],gc=w[p]*Z[k]*R[i]*dC[j];
     if(mode==1){double u=gz*tangent[3LL*p]+gr*tangent[3LL*p+1]+gc*tangent[3LL*p+2];if(u!=0)atomicAdd(grid+ix,u);}
     else {double v0=residual[ix];az+=gz*v0;ar+=gr*v0;ac+=gc*v0;}
   }
 }
 if(mode==2){a[t]=az;b[t]=ar;e[t]=ac;__syncthreads();
 for(int s=blockDim.x/2;s;s/=2){if(t<s){a[t]+=a[t+s];b[t]+=b[t+s];e[t]+=e[t+s];}__syncthreads();}
 if(t==0){grad[3LL*p]=a[0];grad[3LL*p+1]=b[0];grad[3LL*p+2]=e[0];}}
}
