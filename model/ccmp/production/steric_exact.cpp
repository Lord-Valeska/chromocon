// Exact pair enumeration, fixed 1 um spatial bins. No approximation of the potential.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <vector>
struct Bin {std::vector<int> ids,near; std::array<double,3> lo,hi;};
extern "C" int steric_exact(int n,const double*x,const double*g,const double*w,const int32_t*grp,int sel,int want_grad,double*value,double*grad,int64_t*counts,int ngrp,double*table){
 if(n<0 || sel < -1 || ngrp<1 || ngrp>1024) return 1;
 std::vector<long double> pairs((size_t)ngrp*ngrp,0.);
 std::fill(table,table+(size_t)ngrp*ngrp,0.);
 *value=0;counts[0]=counts[1]=counts[2]=0;
 if(want_grad)std::fill(grad,grad+3LL*n,0.);
 std::map<std::array<int64_t,3>,int> index;std::vector<Bin> bins;std::vector<int> belong(n);
 for(int i=0;i<n;i++){
  if(!std::isfinite(g[i])||!std::isfinite(w[i])||w[i]<0||grp[i]<0||grp[i]>=ngrp)return 2;
  std::array<int64_t,3> key{};for(int d=0;d<3;d++){double v=x[3LL*i+d];if(!std::isfinite(v)||std::abs(v)>1e9)return 2;key[d]=(int64_t)std::floor(v);}
  auto it=index.find(key);int id;
  if(it==index.end()){id=bins.size();index.emplace(key,id);Bin b;for(int d=0;d<3;d++)b.lo[d]=b.hi[d]=x[3LL*i+d];bins.push_back(std::move(b));}else id=it->second;
  auto &b=bins[id];b.ids.push_back(i);belong[i]=id;for(int d=0;d<3;d++){b.lo[d]=std::min(b.lo[d],x[3LL*i+d]);b.hi[d]=std::max(b.hi[d],x[3LL*i+d]);}
 }
 for(const auto &entry:index){const auto &key=entry.first;auto &a=bins[entry.second];for(int i=-4;i<=4;i++)for(int j=-4;j<=4;j++)for(int k=-4;k<=4;k++){
  auto it=index.find({key[0]+i,key[1]+j,key[2]+k});if(it==index.end())continue;const auto &b=bins[it->second];double d2=0;for(int d=0;d<3;d++){double t=std::max({0.,a.lo[d]-b.hi[d],b.lo[d]-a.hi[d]});d2+=t*t;}if(d2<=9.+1e-10)a.near.push_back(it->second);
 }}
 long double total=0;int64_t intra=0,inter=0,candidates=0;
 for(int i=0;i<n;i++){
  if(sel>=0&&grp[i]!=sel)continue;double vi=0;const double xi=x[3LL*i],yi=x[3LL*i+1],zi=x[3LL*i+2];
  for(int bid:bins[belong[i]].near)for(int j:bins[bid].ids){bool same=grp[i]==grp[j];if(i==j||(sel<0&&j<i)||(sel>=0&&same&&j<i))continue;if(same&&std::abs(g[i]-g[j])<2e6)continue;++candidates;
   double dx=xi-x[3LL*j],dy=yi-x[3LL*j+1],dz=zi-x[3LL*j+2],d2=dx*dx+dy*dy+dz*dz;if(d2>9.)continue;
   double pot=.1*w[i]*w[j]*std::exp(-d2/.32);vi+=pot;int a=std::min(grp[i],grp[j]),b=std::max(grp[i],grp[j]);pairs[(size_t)a*ngrp+b]+=pot;if(same)++intra;else ++inter;
   if(want_grad){double m=-pot/.16;grad[3LL*i]+=m*dx;grad[3LL*i+1]+=m*dy;grad[3LL*i+2]+=m*dz;if(sel<0||same){grad[3LL*j]-=m*dx;grad[3LL*j+1]-=m*dy;grad[3LL*j+2]-=m*dz;}}
  }total+=vi;
 }for(size_t i=0;i<pairs.size();i++)table[i]=(double)pairs[i];*value=(double)total;counts[0]=intra;counts[1]=inter;counts[2]=candidates;return 0;
}

// Exact pairs incident to a fixed support of selected controls.
extern "C" int steric_subset(int n,const double*x,const double*g,const double*w,const int32_t*grp,int sel,const int32_t*active,int want_grad,double*value,double*grad,int64_t*counts,int ngrp,double*table){
 if(n<0 || sel < -1 || ngrp<1 || ngrp>1024) return 1;
 std::vector<long double> pairs((size_t)ngrp*ngrp,0.);
 std::fill(table,table+(size_t)ngrp*ngrp,0.);
 *value=0;counts[0]=counts[1]=counts[2]=0;
 if(want_grad)std::fill(grad,grad+3LL*n,0.);
 std::map<std::array<int64_t,3>,int> index;std::vector<Bin> bins;std::vector<int> belong(n);
 for(int i=0;i<n;i++){
  if(!std::isfinite(g[i])||!std::isfinite(w[i])||w[i]<0||grp[i]<0||grp[i]>=ngrp)return 2;
  std::array<int64_t,3> key{};for(int d=0;d<3;d++){double v=x[3LL*i+d];if(!std::isfinite(v)||std::abs(v)>1e9)return 2;key[d]=(int64_t)std::floor(v);}
  auto it=index.find(key);int id;
  if(it==index.end()){id=bins.size();index.emplace(key,id);Bin b;for(int d=0;d<3;d++)b.lo[d]=b.hi[d]=x[3LL*i+d];bins.push_back(std::move(b));}else id=it->second;
  auto &b=bins[id];b.ids.push_back(i);belong[i]=id;for(int d=0;d<3;d++){b.lo[d]=std::min(b.lo[d],x[3LL*i+d]);b.hi[d]=std::max(b.hi[d],x[3LL*i+d]);}
 }
 for(const auto &entry:index){const auto &key=entry.first;auto &a=bins[entry.second];for(int i=-4;i<=4;i++)for(int j=-4;j<=4;j++)for(int k=-4;k<=4;k++){
  auto it=index.find({key[0]+i,key[1]+j,key[2]+k});if(it==index.end())continue;const auto &b=bins[it->second];double d2=0;for(int d=0;d<3;d++){double t=std::max({0.,a.lo[d]-b.hi[d],b.lo[d]-a.hi[d]});d2+=t*t;}if(d2<=9.+1e-10)a.near.push_back(it->second);
 }}
 long double total=0;int64_t intra=0,inter=0,candidates=0;
 for(int i=0;i<n;i++){
  if(grp[i]!=sel||!active[i])continue;double vi=0;const double xi=x[3LL*i],yi=x[3LL*i+1],zi=x[3LL*i+2];
  for(int bid:bins[belong[i]].near)for(int j:bins[bid].ids){bool same=grp[i]==grp[j];if(i==j||(sel<0&&j<i)||(same&&active[j]&&j<i))continue;if(same&&std::abs(g[i]-g[j])<2e6)continue;++candidates;
   double dx=xi-x[3LL*j],dy=yi-x[3LL*j+1],dz=zi-x[3LL*j+2],d2=dx*dx+dy*dy+dz*dz;if(d2>9.)continue;
   double pot=.1*w[i]*w[j]*std::exp(-d2/.32);vi+=pot;int a=std::min(grp[i],grp[j]),b=std::max(grp[i],grp[j]);pairs[(size_t)a*ngrp+b]+=pot;if(same)++intra;else ++inter;
   if(want_grad){double m=-pot/.16;grad[3LL*i]+=m*dx;grad[3LL*i+1]+=m*dy;grad[3LL*i+2]+=m*dz;if(same&&active[j]){grad[3LL*j]-=m*dx;grad[3LL*j+1]-=m*dy;grad[3LL*j+2]-=m*dz;}}
  }total+=vi;
 }for(size_t i=0;i<pairs.size();i++)table[i]=(double)pairs[i];*value=(double)total;counts[0]=intra;counts[1]=inter;counts[2]=candidates;return 0;
}
