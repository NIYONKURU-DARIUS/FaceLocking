import numpy as np
import matplotlib.pyplot as plt

# Time
t = np.linspace(0, 0.09*10, 10000)

# Signals
y1 = 5 * np.sin(100 * np.pi * t)
y2 = 5 * np.sin(110 * np.pi * t)

# Superposition
y = y1+y2

# Plot
plt.figure(figsize=(12, 6))

plt.plot(t, y1, label="y1 = 5sin(100πt)")
plt.plot(t, y2, label="y2 = 5sin(110πt)")
plt.plot(t, y, label="y1 + y2", linewidth=2)

plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.title("Beat Frequency of Two Signals")
plt.grid(True)
plt.legend()

plt.show()

# Calculate frequencies
f1 = 100 * np.pi / (2 * np.pi)
f2 = 1000 * np.pi / (2 * np.pi)

# Beat frequency and period
beat_frequency = abs(f2 - f1)
beat_period = 1 / beat_frequency

print("Frequency of y1:", f1, "Hz")
print("Frequency of y2:", f2, "Hz")
print("Beat frequency:", beat_frequency, "Hz")
print("Beat period:", beat_period, "seconds")