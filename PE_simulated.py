#!/usr/bin/env python3

import numpy as np
import matplotlib
from matplotlib import pyplot as plt
from scipy.stats import norm
import os,glob,re
import pandas as pd
import random
import corner
from datetime import datetime
import bilby
from scipy.special import logsumexp
import pickle
import shutil
from george import kernels
import george
import scipy.optimize as op


from bilby.core.utils import setup_logger
import argparse

def parser():
    """Parses command line arguments"""
    parser = argparse.ArgumentParser(prog='PE_simulated.py',description='.')

    # arguments for reading in a data file
    parser.add_argument('-t0', '--t0', type=int, default=2, help='Start of observations, in days post-merger (int. 1 to 5)')
    parser.add_argument('-cadence', '--cadence', type=int, default=5, help='cadence of observations')
    parser.add_argument('-DL', '--DL', type=int, default=200, help='Kilonova distance')
    parser.add_argument('-col', '--col', type=str, default='blue', help='Kilonova colour')
    parser.add_argument('-filt', '--filt', type=str, default='r', help='Filters')
    return parser.parse_args()

args = parser()


t_0 = args.t0 #Start in days post-merger
cadence = args.cadence
D_L = args.DL
filters = str.split(args.filt,',')
colour = args.col
sig = 1. #The model uncertainty

instrument = 'LSST'


#Initialising the GP results
GPs = {}
y_training = {}
data = {}
yy = {}
xx = {}
x_training = {}
y_training = {}
kernel = {}

#Results below for alt. kernel
#res = {}
#res['i'] = np.array([5.74629194, -4.72815716, -1.32047652,  1.39098705,  3.20458217,
#	   -9.56911882, -4.48944518,  4.31813213])
#res['g'] = np.array([6.00835725, -5.15046825,  2.64428955,  3.79674062,  2.82920342,
#	   -8.64847411, -4.87722661,  1.09778373])
#res['r'] = np.array([1.22730304, -2.36072901, -2.32259618,  0.39374007,  1.83021663,
#       -5.45684471, -2.5345787 ,  0.63759249])
#res['z'] = np.array([1.18335064, -2.35518134, -2.31562439,  0.3729787 ,  1.78744023,
#       -5.4948163 , -2.51290158,  0.59519533])



for x in filters:
        data[x] = np.load("lightcurves/{}/KN_{}.npy".format(instrument,x))
        yy[x] = np.array(data[x][:,-1])
        xx[x] = np.array([data[x][:,0],data[x][:,1],data[x][:,2],data[x][:,3]]).T
        yy[x] = np.delete(yy[x],np.where(xx[x][:,0]>=12.),axis=0)
        xx[x] = np.delete(xx[x],np.where(xx[x][:,0]>=12.),axis=0)
        yy[x] = np.delete(yy[x],np.where(xx[x][:,-1]==9.),axis=0)
        xx[x] = np.delete(xx[x],np.where(xx[x][:,-1]==9.),axis=0)
        x_training[x] = xx[x]
        y_training[x] = yy[x]
        print('About to run GPR on {} band'.format(x))
        print(datetime.now())
        kernel[x] = kernels.ExpSquaredKernel([3,.01,.01,1.4],ndim=4)+kernels.ExpSquaredKernel([.5],ndim=4,axes=[0])
        #kernel[x] = kernels.ExpSquaredKernel([2,.03,.03,1.4],ndim=4)+kernels.ExpSquaredKernel([2,.03,.03,1.4],ndim=4) #Alt. kernel
        gp = george.GP(kernel[x], solver=george.HODLRSolver, tol=1e-5)
        gp.compute(x_training[x], .2*np.ones(len(x_training[x])))
        #gp.compute(x_training[x], .5*np.ones(len(x_training[x]))) #Alt. kernel
        #gp.set_parameter_vector(res[x]) #Akt. kernel
        GPs[x] = gp
        print('Run complete')
        print(datetime.now())


def app_m(D,M):
    return M-5+5*np.log10(D*10**6)

timeindex = np.arange(t_0,10,cadence)

'''
Below we defined a test kilonova. This can be changed to the desired parameters. The kilonova is simulated
from the trained GP.
'''
Truth = {'t0':t_0, 'dl':D_L, 'mej':0.02,'mejb':0.07,'vej':0.19,'vejb':0.24,'Xlan':1.48,'Xlanb':4.0}

if colour=='red':
    Truth = {'t0':t_0, 'dl':D_L, 'mej': 0.09, 'vej': 0.15, 'Xlan': 1.5, 'mejb': 0.03, 'vejb': 0.2, 'Xlanb': 4.5}


#m5 is the thresholds used for whether an observation is made. This can be modified as needed.

m5 = {'u':23.9,'g':25.0,'r':24.7,'i':24.0,'z':23.3,'y':22.1}

r_err = np.random.uniform(-1,1)
observation = {}
time_index = {}
for x in filters:
    xtest_b = np.array([[timeindex[y],Truth['mejb'],Truth['vejb'],Truth['Xlanb']] for y,t in enumerate(timeindex)])
    xtest_r = np.array([[timeindex[y],Truth['mej'],Truth['vej'],Truth['Xlan']] for y,t in enumerate(timeindex)])
    y_pred_blue, sigma_blue = GPs[x].predict(y_training[x],xtest_b,return_var=True)
    y_pred_red, sigma_red = GPs[x].predict(y_training[x],xtest_r,return_var=True)
    KNLC =  -2.5*np.log10(10**(-y_pred_blue *0.4) + 10**(-y_pred_red *0.4))
    observation[x] = app_m(D_L,KNLC) 
    time_index[x] = timeindex - t_0

observations = {}
for x in filters:
    time_index[x] = np.array([time for time, mag in zip(time_index[x], observation[x]) if mag <= m5[x]])
    observations[x] = np.array([mag for mag in observation[x] if mag <= m5[x]])

print(observations)

for x in filters:
    if len(observations[x]) == 0:
        exit()




def like_single(args):
    #The log-likelihood function
    t0, dl, mej, vej, Xlan, mej_b, vej_b, Xlan_b = args
    filter_sum_prob = {}
    KN_modeltest = {}
    for x in filters:
        index = time_index[x] + t0
        xtestb = np.array([[index[y],mej_b,vej_b,Xlan_b] for y,t in enumerate(index)])
        xtestr = np.array([[index[y],mej,vej,Xlan] for y,t in enumerate(index)])
        ypredblue, sigb  = GPs[x].predict(y_training[x],xtestb,return_var=True)
        ypredred,  sigr = GPs[x].predict(y_training[x],xtestr,return_var=True)
        kn =  -2.5*np.log10(10**(-ypredblue*0.4) + 10**(-ypredred*0.4))
        KN_modeltest[x] = app_m(dl,kn)
        filter_sum_prob[x] = np.sum(norm.logpdf(KN_modeltest[x],loc=observations[x],scale=sig))
    return np.sum([filter_sum_prob[x] for x in filters])


class KNmodelprob(bilby.Likelihood):
    def __init__(self, nthreads=None):
        self.parameters = {'t0':None, 'dl': None, 'mej': None, 'vej': None, 'Xlan': None,'mej_b': None, 'vej_b': None, 'Xlan_b': None, 'vfrac':None}
        self._marginalized_parameters=[]
    def log_likelihood(self):
        t0 = self.parameters['t0']
        dl = self.parameters['dl']
        mej = self.parameters['mej']
        vej = self.parameters['vej']
        Xlan = self.parameters['Xlan']
        mej_b = self.parameters['mej_b']
        vej_b = self.parameters['vej_b']
        Xlan_b = self.parameters['Xlan_b']
        vfrac = self.parameters['vfrac']
        args = [t0, dl, mej, vej, Xlan, mej_b, vej_b, Xlan_b]
        prob = like_single(args)
        return prob
        @property
        def marginalized_parameters(self):
            return self._marginalized_parameters

def convert_x_y_to_z(parameters):
    parameters['vfrac'] = parameters['vej_b'] - parameters['vej']
    return parameters

priors = bilby.core.prior.PriorDict(conversion_function=convert_x_y_to_z)



'''
Below we define the priors. The distance is fixed in this analysis, but can be re-added
as a parameter.
'''

priors['dl'] = bilby.prior.Uniform(minimum=D_L * 0.8,maximum=D_L * 1.2,name='dl')
priors['t0'] = bilby.prior.Uniform(minimum=0.,maximum=10.,name='t0')
priors['mej'] = bilby.prior.Uniform(minimum=0.001,maximum=0.1,name='mej')
priors['vej'] = bilby.prior.Uniform(minimum=0.05,maximum=0.3,name='vej')
priors['Xlan'] = bilby.prior.Uniform(minimum=1.,maximum=2.,name='Xlan')
priors['mej_b'] = bilby.prior.Uniform(minimum=0.001,maximum=0.1,name='mej_b')
priors['vej_b'] = bilby.prior.Uniform(minimum=0.05,maximum=0.3,name='vej_b')
priors['Xlan_b'] = bilby.prior.Uniform(minimum=2.,maximum=5.,name='Xlan_b')
priors['vfrac'] = bilby.prior.Constraint(minimum=0.,maximum=0.29,name='vfrac')

print('About to run sampler')
print(datetime.now())

now = datetime.now()
l = '{}'.format(now.strftime("%Y-%m-%d"))

rpath = f"Filt{''.join(filters)}_{colour}_{str(int(t_0))}day_{str(int(D_L))}Mpc_{str(int(cadence))}cad_{l}"

os.mkdir(rpath)


f = open(f"{rpath}/metadata.txt","w+")
f.write("#"*16)
f.write("\n")
f.write(f"Metadata for run run on {l} \n")
f.write(f"Start time {t_0} days \n")
f.write(f"Priors {priors} \n")
f.write(f"Cadence {cadence} days \n")
f.write(f"Filters {filters} \n" )
f.write(f"Sigma {sig}\n")
f.write(f"Data {observations}\n")
f.write(f"Time (days) {time_index}\n")
f.write(f"Ejecta Parameters {Truth}\n")
f.write(f"Distance {D_L} Mpc\n")
f.write("#"*16)
f.close()


setup_logger(outdir=rpath, label=l, log_level='DEBUG')

"""
# Configure the normalising flow
d = dict(lr=0.001,
         batch_size=500,
         val_size=0.1,
         max_epochs=500,
         patience=100,
         cooldown=100,
         model_parameters = dict(n_neurons=4,
                                 n_layers=2,
                                 n_blocks=4,
                                 ftype='realnvp',
                                 kwargs=dict(batch_norm_between_layers=True,
                                             linear_transform='lu'
                                             )
                                 )
         )


sampler = bilby.run_sampler(
    KNmodelprob(), priors, sampler='dynesty', outdir=rpath, label=l,
    save=True,
    nlive=2000,                # More live points for smoother posteriors
    acceptance_threshold=0.01, # Acceptance threshold
    analytic_priors=True,      # The priors can be sampled from directly
    rescale_parameters=True,   # Rescale to [-1, 1]
    #flow_config=d,             # Configure normalising flows
    expansion_fraction=1.0,    # Expanded the learnt contours
    maximum_uninformed=2000,   # Maximum number of iterations without training flow
    training_frequency=None,   # Don't for the algorithm to train
    train_on_empty=True,       # Train when pool is mepty
    reset_weights=False,       # Don't reset the model when training
    poolsize=2000,             # Base poolsize
    update_poolsize=True,      # Update poolsize based on acceptance
    max_poolsize_scale=10,     # Maximum poolsize (20K)
    drawsize=2000,             # Points drawn when populating pool
    multiprocessing=True,      # Use multiprocessing to speed things up
    n_pool=4,                  # Number of threads for multiprocessing
    max_threads=5,             # Max threads (allows one for pytorch)
    boundary_inversion=True,   # Allow inversion at boundaries if samples rail against the prior
    detect_edges=True,         # Detect which edge to apply inversion or opt to not apply it
    update_bounds=True,        # Update rescaling druing sampling
    inversion_type='split',    # If inversion is applied split rather than duplicate
    seed=1234,                 # Random seed
    plot=True,                 # General plots
    proposal_plots=True,       # Plots to aid with diagnosing problems
)
"""

sampler = bilby.core.run_sampler(KNmodelprob(), priors, sampler='dynesty', outdir=rpath, nlive=250)

print('Run complete')
print(datetime.now())

np.savetxt(f"{rpath}/posterior",np.array(sampler.posterior))

sampler.plot_corner(truth={'t0':t_0,'dl': Truth['dl'],'mej':Truth['mej'],'vej':Truth['vej'],'Xlan':Truth['Xlan'],'mej_b':Truth['mejb'],'vej_b':Truth['vejb'],'Xlan_b':Truth['Xlanb']})
