import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint #, simps
#from numba import jit

#@jit(nopython=True)
def ecuacion(z,t,lam):
    y,v=z
    dydt=v
    dvdt=-(1+lam*np.sin(t)**2)*y
    return dydt,dvdt


t=np.linspace(0,4*np.pi,1000)
def map(lam):
    sol=odeint(ecuacion,[1,0],t,args=(lam,))
    return sol[-1,1]

map=np.vectorize(map)
lam=np.linspace(-2.5,0,500)
plt.plot(lam,map(lam))
plt.ylim(-1,1)
plt.ylabel(r'$\dot{y}(4\pi,\lambda)$')
plt.xlabel(r'$\lambda$')
plt.hlines(0,-2.5,0,'red')
plt.grid()
plt.show()

def der(f,x,h=1e-5):
    return (f(x+h)-f(x-h))/(2*h)

def newton_raphson(f,x,n_ite=10):
    x0 = x    
    for i in range(n_ite):
        x1 = x0-f(x0)/(der(f,x0))
        x0 = x1
    return x1
eig = [newton_raphson(map,-2.3),newton_raphson(map,-2.1),newton_raphson(map,-1.75),newton_raphson(map,-1)]

for i in eig:
    print(np.sqrt(-i))