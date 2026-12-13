import numpy as np
from . import geometry as D2A, adjoint as d2b, kernel
R=.15
def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def panel_plan(k,p,A,sigma,radius=R):
    S=np.diag([1/sigma[1],1/sigma[0],1/sigma[0]])@A
    den=k[4:len(p)+3]-k[1:len(p)]
    require(np.all(den>0),'DERIVATIVE_DENOM')
    vel=3e6*np.diff(p,axis=0)/den[:,None]
    bound=np.linalg.norm(vel@S.T,axis=1)+np.linalg.norm(S,2)*6*radius*1e6/den
    return [(float(k[i]),float(k[i+1]),max(1,int(np.ceil(max(bound[i-3:i])*(k[i+1]-k[i])/5e5)))) for i in range(3,len(p)) if k[i+1]>k[i]]

class Bank:
    def __init__(self, copies, plans, order: int):
        self.items = []
        for copy, plan in zip(copies, plans):
            genomes, weights = D2A.nodes_from_plan(plan, order)
            self.items.append({"copy": copy, "weights": weights, "basis": d2b.design(copy["knots"], genomes)})
        self.nodes = int(sum(item["weights"].size for item in self.items))

    def positions(self, coeffs, transform, s):
        parts = [d2b.raw_nodes_from_coeff(item["basis"], coeff, transform, s) for item, coeff in zip(self.items, coeffs)]
        return (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
                np.concatenate([p[2] for p in parts]), np.concatenate([item["weights"] for item in self.items]))

    def forward(self, coeffs, transform, s, sigma, origin, shape):
        return kernel.smooth_forward(*self.positions(coeffs, transform, s), *sigma, origin, shape)

    def gradient_from_probe(self, coeffs, transform, s, sigma, origin, shape, probe, matrix):
        mz, mr, mc, weights = self.positions(coeffs, transform, s)
        residual = d2b.resample_adjoint(probe, probe == probe, origin, shape, None) if False else None
        del residual
        return mz, mr, mc, weights

def Bank_gradient(self, coeffs, transform, s, sigma, origin, shape, raw_residual, matrix):
    mz, mr, mc, weights = self.positions(coeffs, transform, s)
    dz, dr, dc = kernel.smooth_vjp(mz, mr, mc, weights, *sigma, origin, shape, raw_residual)
    raw = np.column_stack([dz, dr, dc])
    grads, offset = [], 0
    for item in self.items:
        count = item["basis"].shape[0]
        grads.append(item["basis"].T @ d2b.apply_AT(matrix, raw[offset:offset + count]))
        offset += count
    return grads

Bank.gradient_of_residual=Bank_gradient
