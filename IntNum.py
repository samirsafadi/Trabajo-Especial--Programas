import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint, simps
#from numba import jit

#@jit(nopython=True)
def ecuacion(z,t,lam):
    y,v=z
    dydt=v
    dvdt=-(1-lam**2*np.sin(t)**2)*y
    return dydt,dvdt

N=5
t=np.linspace(0,N*np.pi/2,1000)


def beta(t,lam):
    b = 2*lam**2*(np.sin(t))**2-1/2
    return b

def integracion(lam):
    sol = odeint(ecuacion, [1, 0], t, args=(lam,))
    b = beta(t,lam)
    y = sol[:, 0]  
    integral = simps(y**4*b, t)  
    return integral
def y1(t,lam):
    sol = odeint(ecuacion, [1, 0], t, args=(lam,))
    #y = sol[:, 0] 
    return sol

integral = np.vectorize(integracion)
lam = np.linspace(0, 1.2, 500)

integrals = integral(lam)

plt.figure(figsize=(10, 6))
plt.plot(lam, integrals)
plt.title(r'Integral en función de $a_{\star}$')
plt.xlabel(r'$a_{\star}$')
plt.ylabel(r'$I(a_{\star})$')
plt.grid()
plt.show()