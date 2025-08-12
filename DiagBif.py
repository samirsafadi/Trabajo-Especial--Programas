import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint #, simps
from numba import jit  # compila funciones


N=5
T=N*np.pi
mu=1 

Deltaxi=0.005
Delta_nu=0.005



n=100 #Cantidad de pasos en integraciones
xi=np.arange(0,np.pi,Deltaxi)

nu=np.arange(0,3,Delta_nu)


@jit(nopython=True)
def nabla_F(t,theta,nu): 
    return -mu*np.sin(theta)+nu**2/2*np.sin(2*theta)*np.sin(t)**2

@jit(nopython=True)
def ecuacion_hamilton(y,t,nu):
    theta,p=y
    dxdt=p
    dpdt= nabla_F(t,theta,nu)
    return dxdt,dpdt


t = np.linspace(0,T/2,n)

def F(xi,nu):
    y0=[xi,0]
    sol = odeint(ecuacion_hamilton,y0 ,t,args=(nu,))
    return sol[-1,1]
    

XI0,Nu0=np.meshgrid(xi,nu)

F_vectorizada=np.vectorize(F)
F_data=F_vectorizada(XI0,Nu0)



fig1, ax1 = plt.subplots(1,1)
niveles=np.array([0.0])
ax1.contour(xi, nu, F_data, niveles)
plt.xlabel(r'$\xi$')
plt.ylabel(r'$a$')
plt.show()
