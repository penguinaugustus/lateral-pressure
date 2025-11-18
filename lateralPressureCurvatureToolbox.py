### this is a toolbox for calculation lateral pressure and related mechanical property.
### first created by Yu Fu on Dec 17 2024

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import simps

EPSILON = 1/4

def SecondDerivative(f, z):
    # return f''(z)
    d2f_dz2 = np.zeros_like(f)
    for i in range(1, len(f) - 1):
        z_prev = z[i - 1]
        z_curr = z[i]
        z_next = z[i + 1]
        
        f_prev = f[i - 1]
        f_curr = f[i]
        f_next = f[i + 1]
        
        h1 = z_curr - z_prev
        h2 = z_next - z_curr
        
        d2f_dz2[i] = 2 * ( (f_next - f_curr) / h2 - (f_curr - f_prev) / h1 ) / (h1 + h2)

    d2f_dz2[0] = (f[2] - 2 * f[1] + f[0]) / ((z[2] - z[1]) * (z[1] - z[0]))
    d2f_dz2[-1] = (f[-1] - 2 * f[-2] + f[-3]) / ((z[-1] - z[-2]) * (z[-2] - z[-3]))
    return d2f_dz2


### calculate chi field ---------------------------------------
def ChiZerothOrder(z, epsilon = EPSILON):
    # the zeroth order solution to chi field. it's a tanh function 
    # chi_0 == tanh(z/epsilon/2**0.5)
    return np.tanh(z/epsilon/2**0.5)


## helper functions that calculates the first order solution to chi -------
def odes(y, xi, C0, epsilon = EPSILON):
    # xi = z/(2**0.5*epsilon)
    y1, y2 = y
    dy1_dxi = y2
    dy2_dxi = (3 * np.tanh(xi)**2 - 1) * y1 + C0 * (1 / np.cosh(xi))**2
    return np.array([dy1_dxi, dy2_dxi])

def rk4_step(y, xi, h, C0):
    k1 = h * odes(y, xi, C0)
    k2 = h * odes(y + 0.5 * k1, xi + 0.5 * h, C0)
    k3 = h * odes(y + 0.5 * k2, xi + 0.5 * h, C0)
    k4 = h * odes(y + k3, xi + h, C0)
    y_next = y + (k1 + 2*k2 + 2*k3 + k4) / 6.0
    return y_next

def shooting_function(s, C0, xi_start, h, N):
    y = np.array([0.0, s])  # Initial conditions: y1(-L) = 0, y2(-L) = s
    xi = xi_start
    for i in range(N):
        y = rk4_step(y, xi, h, C0)
        xi += h
    y1_L = y[0]
    return y1_L  # We want y1(L) = 0

def secant_method(s0, s1, C0, tol, xi_start, h, N, max_iter=100):
    f_s0 = shooting_function(s0, C0, xi_start, h, N)
    f_s1 = shooting_function(s1, C0, xi_start, h, N)
    iter_count = 0
    while abs(f_s1) > tol and iter_count < max_iter:
        if f_s1 == f_s0:
            print("Division by zero in secant method.")
            break
        s_new = s1 - f_s1 * (s1 - s0) / (f_s1 - f_s0)
        s0, f_s0 = s1, f_s1
        s1, f_s1 = s_new, shooting_function(s_new, C0, xi_start, h, N)
        iter_count += 1
        # print(f"Iteration {iter_count}: s = {s_new}, f(s) = {f_s1}")
    if iter_count == max_iter:
        print("Secant method did not converge within the maximum number of iterations.")
    return s1

## helper functions ends-------

def ChiFirstOrder(C0, z, epsilon = EPSILON):
# normally z = np.linspace(-5,5,2000)
    s0 = -1.0
    s1 = 1.0
    N = len(z) - 1 #10000 
    tol = 1e-6 
    xi = z/(2**0.5*epsilon)
    L = xi[-1] 
    xi_start = xi[0] 
    xi_end = xi[-1] 
    # print(f'xi_start: {xi_start}')
    # print(f'xi_end: {xi_end}')
    h = (xi_end - xi_start) / N

    f_s0 = shooting_function(s0, C0, xi_start, h, N)
    f_s1 = shooting_function(s1, C0, xi_start, h, N)
    while f_s0 * f_s1 > 0:
        s0 -= 1.0
        s1 += 1.0
        f_s0 = shooting_function(s0, C0, xi_start, h, N)
        f_s1 = shooting_function(s1, C0, xi_start, h, N)
        if abs(s0) > 100 or abs(s1) > 100:
            print("Unable to find suitable initial guesses for s.")
            break

    s_optimal = secant_method(s0, s1, C0, tol, xi_start, h, N,)
    # print(f"Optimal initial slope s = {s_optimal}")

    y_values = np.zeros((N+1, 2))
    y_values[0] = [0.0, s_optimal]
    xi = xi_start

    for i in range(N):
        y_values[i+1] = rk4_step(y_values[i], xi, h, C0)
        xi += h

    f1_values = y_values[:, 0]
    return f1_values

def Chi(chi0, chi1, epsilon = EPSILON):
# chi = chi0 + epsilon * chi1
    return chi0 + epsilon * chi1

def C0Linear(psi, rho, rhomax, rhomin, psimin, psimax, A = 0.25, B = -0.25):
# C0 == A psi + B rho
# psi, rho from -3 ~ 3??
# be careful about the range of A and B. start with pm 0.25
    return A * psi/(psimax - psimin) + B * (rho-rhomin)/(rhomax - rhomin)

# calculate lateral pressure
def LpPolymerTerm(phi, z):
    # zeroZ = int((len(z)-1)/2)
    polymer_term = np.zeros_like(z)
    polymer_term = - SecondDerivative(phi, z)**2
    return polymer_term

def Lpf2dTerm(f2d, C0, z, epsilon = EPSILON):
    # print(f'EPSILON: {epsilon}')
    chi = Chi(ChiZerothOrder(z, epsilon) ,ChiFirstOrder(C0, z, epsilon), epsilon)
    return -3/2**0.5*epsilon*f2d*SecondDerivative(chi, z)**2

# calculate curvature
def kappaC0(s, z):
    #this is kappa c0
    return simps(s*z, z)

# calculate tension + curvature correction
