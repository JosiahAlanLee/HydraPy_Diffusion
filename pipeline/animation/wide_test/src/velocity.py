import numpy as np
def velocity(x, y, t):
    # nonlinear surge: near-flat stall, steep rise at t=5, decay by t=7.5
    s = 1.0 / (1.0 + np.exp(-(t - 5.0) / 0.45)) * 1.0 / (1.0 + np.exp((t - 7.3) / 0.6))
    A = 0.02 + 0.05 * s
    phi = 2 * np.pi * 0.10 * t
    th = 2 * np.pi * (x + 0.5 * y) + phi
    c = np.cos(th)
    vx = 2 * np.pi * 0.5 * A * c
    vy = -2 * np.pi * A * c
    # counter-moving high-frequency band (wider amplitude than round 11)
    B = 0.012 + 0.045 * s
    th2 = 2 * np.pi * (-3 * x + 2 * y) - 1.5 * phi
    c2 = np.cos(th2)
    vx += 2 * np.pi * 2 * B * c2
    vy += 2 * np.pi * 3 * B * c2
    return vx, vy
