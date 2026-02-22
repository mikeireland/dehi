"""
A simple digitally enhanced homodyne interferometry
simulator. No process noise is included, but measurement noise is.

It is completely in script form, which is not good practice. 
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import max_len_seq

# input optical displacement in nm
# This is what should be returned...
input_displacement = 80 

wave = 1.55e-6 # wavelength of the light in meters
c = 3e8 # speed of light in m/s
f = c/wave # frequency of the light in Hz
T = 1e-4 # total simulation time in seconds
dt = 1e-9 # time step in seconds
chip_rate = 1e8 # chip rate in Hz
sample_rate = 2e8 # sampling rate in Hz, must be at least 2x the chip rate to satisfy Nyquist
mseq_ln2_length = 10 # m-parameter of the maximal length sequence (m-sequence) generator.
tau_det = 2e-9 # detector time constant in seconds
laser_power = 0.1e-3 # power of the laser in watts - includes system losses
d1 = 1 # distance to the first reflection in meters
r1 = 0.04 # reflectivity of the first reflection
d2 = 4.5 + 0.3e-6 # distance to the second reflection in meters
r2 = 0.1    # reflectivity of the second reflection

d2 += input_displacement * 1e-9 
#-------------------
# Generate the psudo-random binary sequence (PRBS) for the transmitted signal
samples_per_chip = int(1/chip_rate/dt) # number of samples per chip
prc = max_len_seq(mseq_ln2_length)[0]  
# repeat each chip for the duration of the chip
x1 = np.repeat(2*prc-1, samples_per_chip) # transmitted signal, where 2*prc-1 maps 0 to -1 and 1 to +1
x2 = np.repeat(2*np.roll(prc,2**(mseq_ln2_length-1))-1, samples_per_chip)
R = np.pi/2 * (x2 + 0.5*x1*x2) #R from Anika's thesis.
R = np.hstack((R, R[0]))
t_R = np.arange(0, len(R)*dt, dt) # time vector for R

def delayed_R(t, tau):
    return np.interp((t - tau) % t_R[-1], t_R, R)

# Now generate the received signal in photons/second.
# We remove the constant phase term 2*pi*f*t, since it does not affect the measurement.
# It would have to be carefully included if we wanted to inclue
# laser frequency noise, but we are not doing that here.
t = np.arange(0, T, dt) # time vector
E1 = np.sqrt(laser_power*r1)*np.exp(1j*(4*np.pi*f*d1/c + delayed_R(t, 2*d1/c)))
E2 = np.sqrt(laser_power*r2)*np.exp(1j*(4*np.pi*f*(d1 + d2)/c + delayed_R(t, 2*(d1 + d2)/c)))

I = np.abs(E1 + E2)**2 # intensity of the received signal in watts
det_resp = np.exp(-(np.arange(0,10)*dt)/tau_det)
det_resp /= np.sum(det_resp) # normalize the detector response 
# Convert to photons/exposure. The energy of a photon is E = h*f, where h is Planck's constant.
h = 6.626e-34 # Planck's constant in J*s
I = I/(h*f) * dt # multiply by dt to get photons per exposure
# Add poisson noise to the intensity measurement to simulate the shot noise of the detector.
I = np.random.poisson(I) # add poisson noise to the intensity measurement
I = np.convolve(I, det_resp, mode='same') # convolve the intensity with the detector response to get the photocurrent

#Next, we need to sample the photocurrent.
dts_per_sample = int(1/sample_rate/dt)
I_sampled = I[::dts_per_sample]
t_sampled = t[::dts_per_sample]

# From here, we analyse the results as we would in a real experiment. 
# We first normalise the sampled intensity, then
# decide based on our coarse knowledge of d1 and d2 whether 
# we are sampling I, -I, Q or -Q. 
# Mathematically, this is equivalent to multiplying the sampled 
# intensity by the phasor representation of the expected phase difference 
# between the two reflections, and then taking the mean of the 
# resulting phasors.

I_mean = np.mean(I_sampled)
I_norm = (I_sampled - I_mean)/I_mean # normalise the intensity measurement

dphi = delayed_R(t_sampled, 2*(d1 + d2)/c) - delayed_R(t_sampled, 2*d1/c) # phase difference between the two reflections
dphi_phasors = np.exp(-1j*dphi) # phasor representation of the phase difference

mean_phasor = np.mean(dphi_phasors * I_norm) 
print(f"Metrology Average in nm: {np.angle(mean_phasor) * 1e9 * wave/(4*np.pi):.3f} nm")