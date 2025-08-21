#!/usr/bin/env python
# coding: utf-8

# # Bee Path in 3D Space (Lorenz Attractor)

# In[1]:


#Importing Libraries

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# Parameters
a, b, c = 10, 28, 2.667

# Initial conditions
x0, y0, z0 = 0.0, 1.0, 1.05
initial_state = [x0, y0, z0]

# Time span
t_span = (0, 40)
t_eval = np.linspace(t_span[0], t_span[1], 10000)

# Define system as per your sheet
def system(t, state):
    x, y, z = state
    dxdt = a * (y - b)         
    dydt = b * x - y - x * z
    dzdt = x * y - c * z
    return [dxdt, dydt, dzdt]

# Solve ODE
sol = solve_ivp(system, t_span, initial_state, t_eval=t_eval)
x, y, z = sol.y

# Plot trajectory
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
ax.plot(x, y, z, lw=0.7, color="purple")

ax.set_title("Bee Path in 3D Space (as per question)")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
plt.show()


# In[5]:


import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# Parameters
a, b, c = 10, 28, 2.667

# Initial conditions
x0, y0, z0 = 0.0, 1.0, 1.05
initial_state = [x0, y0, z0]

# Time span
t_span = (0, 40)
t_eval = np.linspace(t_span[0], t_span[1], 10000)

# Lorenz system (corrected)
def lorenz(t, state):
    x, y, z = state
    dxdt = a * (y - x)          # corrected Lorenz equation
    dydt = b * x - y - x * z
    dzdt = x * y - c * z
    return [dxdt, dydt, dzdt]

# Solve ODE using the correct function
sol = solve_ivp(lorenz, t_span, initial_state, t_eval=t_eval)
x, y, z = sol.y

# Plot trajectory
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
ax.plot(x, y, z, lw=0.7, color="purple")

ax.set_title("Bee Path in 3D Space (Lorenz Attractor)")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
plt.show()


# In[ ]:




