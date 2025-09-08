import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ['CUDA_LAUNCH_BLOCKING']="1"
os.environ['TORCH_USE_CUDA_DSA'] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from scipy.integrate import odeint
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from tqdm import tqdm
import time
import os
import pandas as pd
import json
import random
import sys
import math
from scipy.stats import norm
from popsummary.popresult import PopulationResult


#torch.set_deterministic(True)
pd.set_option('display.float_format', '{:.16f}'.format)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Using device:", device)
torch.set_default_device(device)
torch.use_deterministic_algorithms(True)


G = 6.67e-11      # Gravitational constant (SI)
Msun = 1.99e30    # Solar mass (kg)
c = 3.0e8         # Speed of light (m/s)

A0 = (96.0 / 5.0) * (np.pi ** (8.0 / 3.0)) * ((G * Msun / c**3) ** (5.0 / 3.0))
A0_torch = torch.tensor(A0, dtype=torch.float32, device=device)

def set_data_seed(s):
    torch.cuda.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    return s

def set_train_seed(s,gen):
    np.random.seed(s)
    torch.manual_seed(s)
    gen.manual_seed(s)
    return s



def dfdt_Newt(t, f, Mc, is_torch):
    if is_torch:
        f = torch.clamp(f, min=0.0) 
    else:
        f=np.clip(f, a_min=0., a_max=f)
        
    if is_torch:
        return A0_torch * Mc ** (5.0 / 3.0) * (f ** (11.0 / 3.0))
    else:
        return A0 * Mc ** (5.0 / 3.0) * (f ** (11.0 / 3.0))

def dfdt_correction(t, f, Mtot, eta, is_torch):
    if is_torch:
        f = torch.clamp(f, min=0.0)
    else:
        np.clip(f, a_min=0., a_max=f)   
    v=np.pi * G*Msun/c**3. *Mtot*f
    correction = 1.0 - (743.0 / 336.0 + 11./4.*eta) * v**(2./3.) + 4.0*np.pi*v
    return correction

def dfdt_15PN(t, f, Mc, Mtot, eta, is_torch):
    if is_torch:
        f = torch.clamp(f, min=0.0)
    else:
        f= np.clip(f, a_min=0., a_max=f)      
    v=np.pi * G*Msun/c**3. *Mtot*f
    correction = 1.0 - (743.0 / 336.0 + 11./4.*eta) * v**(2./3.) + 4.0*np.pi*v
    if is_torch:
        return A0_torch * Mc ** (5.0 / 3.0) * (f ** (11.0 / 3.0)) * correction
    else:
        return A0 * Mc ** (5.0 / 3.0) * (f ** (11.0 / 3.0)) * correction

def chirp_frequency(Mtot):
    return 1./(np.pi*2.**(3./2.) * G * Msun / c**3 * Mtot)

def generate_frequency_data_15PN(Mc, Mtot, eta, t, is_torch):
    f0 = chirp_frequency(Mtot)
    
    def ode_wrapper(t_local, f_local):
        return dfdt_15PN(t_local, f_local, Mc, Mtot, eta, is_torch)
        
    sol = solve_ivp(
        fun=ode_wrapper,
        t_span=(t[0], t[-1]),
        y0=[f0],
        t_eval=t,
        method='RK45', 
    )
    
    return sol.y[0]

def get_lr(optimizer):
    for param_group in optimizer.param_groups:
        return param_group['lr']

def MchirpEMTOT(eta, Mtot):
    return Mtot*eta**(3./5.)


def boundary_loss(output, feature_mins, feature_maxs, penalty_weight=1.0):
    lower_penalty = torch.relu(feature_mins - output)*torch.relu(feature_mins - output)  # Penalty for going below min
    upper_penalty = torch.relu(output - feature_maxs)*torch.relu(output - feature_maxs)  # Penalty for exceeding max
    
    penalty = penalty_weight * (lower_penalty + upper_penalty).sum()
    
    return penalty

class ChirpMassConstraintLoss(nn.Module):
    def __init__(self, weight=1.0):
        super(ChirpMassConstraintLoss, self).__init__()
        self.weight = weight 

    def forward(self, M_chirp, M_tot):
        constraint_violation = M_chirp - 0.435 * M_tot
        penalty = torch.clamp(constraint_violation, min=0)  # Only penalize violations (positive values)
        return self.weight * penalty.mean()  


def dataset_generation_Mtot_eta(limits,t,num_datasets,is_torch):
    
    Mtot_min_gen=limits[0][0]
    Mtot_max_gen=limits[0][1]
    eta_min_gen=limits[1][0]
    eta_max_gen=limits[1][1]

    datasets=[]
    
    for _ in range(num_datasets):
        
        eta = np.random.uniform(eta_min_gen, eta_max_gen)
        Mtot = np.random.uniform(Mtot_min_gen, Mtot_max_gen)
        Mc = Mtot * eta**(3./5.)
        m1 = Mtot/2.*(1.+np.sqrt(1.-4.*eta))
        m2 = Mtot/2.*(1.-np.sqrt(1.-4.*eta))
        
        f = generate_frequency_data_15PN(Mc, Mtot, eta, t, is_torch)
        #df = np.gradient(f, t)
        df_Newt = []
        df_corr = []
        for i in range(len(f)):
            val_Newt = dfdt_Newt(t, f[i], Mc, is_torch)
            val_corr = dfdt_correction(t, f[i], Mtot, eta, is_torch)
            df_Newt.append(val_Newt)
            df_corr.append(val_corr)
        datasets.append({
            'f': f,       
            'df_Newt': df_Newt,
            'df_corr': df_corr,      
            'm1': m1,
            'm2': m2,
            'Mc': Mc,
            'Mtot': Mtot,
            'eta': eta
        })
    
    return datasets



def dataset_generation_m1_m2(limits,t,num_datasets,is_torch):
    
    m1_min_gen=limits[0][0]
    m1_max_gen=limits[0][1]
    m2_min_gen=limits[1][0]
    m2_max_gen=limits[1][1]

    datasets=[]
    
    for _ in range(num_datasets):
        m1 = np.random.uniform(m_min, m_max)
        m2 = np.random.uniform(m_min, m_max)
        if m1<m2:
            m1_c=cp.copy(m1)
            m2_c=cp.copy(m2)
            m1=m2_c
            m2=m1_c
        Mtot = m1+m2
        Mc = (m1*m2)**0.6/(m1+m2)**0.2
        eta = m1*m2/(m1+m2)**2.
        
        f = generate_frequency_data_15PN(Mc, Mtot, eta, t, is_torch)
        df_Newt = []
        df_corr = []
        for i in range(len(f)):
            val_Newt = dfdt_Newt(t, f[i], Mc, is_torch)
            val_corr = dfdt_correction(t, f[i], Mtot, eta, is_torch)
            df_Newt.append(val_Newt)
            df_corr.append(val_corr)
        datasets.append({
            'f': f,       
            'df_Newt': df_Newt,
            'df_corr': df_corr,      
            'm1': m1,
            'm2': m2,
            'Mc': Mc,
            'Mtot': Mtot,
            'eta': eta
        })
    

    return datasets



def smoothing(x,x_min,delta_x):
    if x<x_min:
        S=0.
    elif x>=x_min+delta_x:
        S=1.
    else:
        x_prime=x-x_min
        f=np.exp(delta_x/x_prime+delta_x/(x_prime-delta_x))
        S=1./(1.+f)
    return S
    
def prob_m1_gwtc3(m_1,lambda_peak,alpha,m_min,delta_m,m_max,mu,sigma):
    uma=1.-alpha
    PL=m_1**(-alpha)*uma/(m_max**uma-m_min**uma)
    Gauss=np.exp(-(m_1-mu)**2./(2.*sigma**2.))/(sigma*np.sqrt(2.*np.pi))
    S=smoothing(m_1,m_min,delta_m)
    prob=((1.-lambda_peak)*PL+lambda_peak*Gauss)*S
    return prob
    
def prob_q_gwtc3(q,m_1,beta_q,m_min,delta_m):
    m_2=m_1*q
    if m_2>m_min and m_2<m_1:
        prob=q**beta_q
    else:
        prob=0.
    S=smoothing(m_2,m_min,delta_m)
    prob*=S
    return prob


def dataset_generation_gwtc3(limits,t,num_datasets,gwtc3_m1_params,gwtc3_q_params,is_torch):
    m1_min_gen=limits[0][0]
    m1_max_gen=limits[0][1]
    q_min_gen=limits[1][0]
    q_max_gen=limits[1][1]

        
    m_grid=np.linspace(m1_min_gen,m1_max_gen,1000)
    p_vals_m=[prob_m1(m,*o3_m1_params) for m in m_grid]
    p_max_m=np.max(p_vals_m)
    
    q_grid=np.linspace(q_min_gen,q_max_gen,1000)
    p_vals_q=[prob_q(q,m,*o3_q_params) for (q,m) in zip(q_grid,m_grid)]
    p_max_q=np.max(p_vals_q)
    
    iter_rej=0
    
    datasets=[]
    
    while iter_rej<1000:
        m_1=np.random.rand()*(m1_max_gen-m1_min_gen)+m1_min_gen
        p_m=prob_m1(m_1,*o3_m1_params)
        u1=np.random.rand()
        if u1<p_m/p_max_m:
            q=np.random.rand()*(q_max_gen-q_min_gen)+q_min_gen
            p_q=prob_q(q,m_1,*o3_q_params)
            u2=np.random.rand()
            if u2<p_q/p_max_q:
                m_2=q*m_1
                
                Mtot = m_1+m_2
                Mc = (m_1*m_2)**0.6/(m_1+m_2)**0.2
                eta = m_1*m_2/(m_1+m_2)**2.
            
                f = generate_frequency_data_15PN(Mc, Mtot, eta, t, is_torch)
                #df = np.gradient(f, t)
                df_Newt = []
                df_corr = []
                for i in range(len(f)):
                    val_Newt = dfdt_Newt(t, f[i], Mc, is_torch)
                    val_corr = dfdt_correction(t, f[i], Mtot, eta, is_torch)
                    df_Newt.append(val_Newt)
                    df_corr.append(val_corr)
                #print(m_1)
                datasets.append({
                    'f': f,       
                    'df_Newt': df_Newt,
                    'df_corr': df_corr,      
                    'm1': m_1,
                    'm2': m_2,
                    'Mc': Mc,
                    'Mtot': Mtot,
                    'eta': eta
                })
                iter_rej+=1
                #print(iter_rej)
    
    return datasets



def bpl(m_1,alpha_1,alpha_2,break_mass,mlow_1,m_max):
    N=(m_max*(m_max/break_mass)**(-alpha_2)-break_mass)/(1-alpha_2)
    N+=(m_max*(m_max/break_mass)**(-alpha_1)-break_mass)/(1-alpha_1)
    p=1./N
    if m_1>=mlow_1 and m_1<break_mass:
        p*=(m_1/break_mass)**(-alpha_1)
    elif m_1>=break_mass and m_1<m_max:
        p*=(m_1/break_mass)**(-alpha_2)
    return p

def norm_lt(m_1,mu,sigma,m_low):
    if m_1>=m_low:
        normal=np.exp(-(m_1-mu)**2./(2.*sigma**2.))/np.sqrt(2.*np.pi)
        z=(m_low-mu)/sigma
        normalization=1.-norm.cdf(z)
        p=normal/(sigma*normalization)
    else:
        p=0.
    return p

def prob_m1_gwtc4(m_1,alpha_1,alpha_2,break_mass,mpp_1,sigpp_1,mpp_2,sigpp_2,mlow_1,delta_m_1,lam_0,lam_1,m_max):
    p=(lam_0*bpl(m_1,alpha_1,alpha_2,break_mass,mlow_1,m_max) + \
       lam_1*norm_lt(m_1,mpp_1,sigpp_1,mlow_1) + \
       (1.-lam_0-lam_1)*norm_lt(m_1,mpp_2,sigpp_2,mlow_1)) * \
       smoothing(m_1,mlow_1,delta_m_1)
    return p

def prob_q_gwtc4(q,m_1,beta,mlow_2,delta_m_2):
    p=q**beta*smoothing(m_1*q,mlow_2,delta_m_2)
    return p

def dataset_generation_gwtc4(limits,t,num_datasets,gwtc4_m1_params,gwtc4_q_params,is_torch):
    m1_min_gen=limits[0][0]
    m1_max_gen=limits[0][1]
    q_min_gen=limits[1][0]
    q_max_gen=limits[1][1]

    
    m_grid=np.linspace(m1_min_gen,m1_max_gen,1000)
    p_vals_m=[prob_m1_gwtc4(m,*gwtc4_m1_params) for m in m_grid]
    p_max_m=np.max(p_vals_m)
    q_grid=np.linspace(q_min_gen,q_max_gen,1000)
    p_vals_q=[prob_q_gwtc4(q,m,*gwtc4_q_params) for (q,m) in zip(q_grid,m_grid)]
    p_max_q=np.max(p_vals_q)
    
    iter_rej=0
    
    
    datasets=[]
    
    while iter_rej<num_datasets:
        m_1=np.random.rand()*(m1_max_gen-m1_min_gen)+m1_min_gen
        p_m=prob_m1_gwtc4(m_1,*gwtc4_m1_params)
        u1=np.random.rand()
        if u1<p_m/p_max_m:
            q=np.random.rand()*(q_max_gen-q_min_gen)+q_min_gen
            p_q=prob_q_gwtc4(q,m_1,*gwtc4_q_params)
            u2=np.random.rand()
            if u2<p_q/p_max_q:
                m_2=q*m_1
            
                Mtot = m_1+m_2
                Mc = (m_1*m_2)**0.6/(m_1+m_2)**0.2
                eta = m_1*m_2/(m_1+m_2)**2.
            
                f = generate_frequency_data_15PN(Mc, Mtot, eta, t, is_torch)
                #df = np.gradient(f, t)
                df_Newt = []
                df_corr = []
                for i in range(len(f)):
                    val_Newt = dfdt_Newt(t, f[i], Mc, is_torch)
                    val_corr = dfdt_correction(t, f[i], Mtot, eta, is_torch)
                    df_Newt.append(val_Newt)
                    df_corr.append(val_corr)
                #print(m_1)
                datasets.append({
                    'f': f,       
                    'df_Newt': df_Newt,
                    'df_corr': df_corr,      
                    'm1': m_1,
                    'm2': m_2,
                    'Mc': Mc,
                    'Mtot': Mtot,
                    'eta': eta
                })
                iter_rej+=1
    return datasets



def dataset_generation(distribution,                    #Choose between ['Mtot_eta','m1_m2','gwtc3','gwtc4']
                      limits,                           #[[par1_min,par1_max],[par2_min,par2_max]]
                      num_datasets,  
                      rep_data,
                      sample_frequency=4096., #[Hz]
                      start_time=-0.01        #[s]      #Merger time at t=0 s
                      ):

    dataset_seed=set_data_seed(rep_data)
    is_torch=False
    
    time_merge=0.
    time_steps=int(sample_frequency*(time_merge-start_time))-int(sample_frequency*(time_merge-start_time)%4)
    t = np.linspace(0., -0.01, time_steps)
    
    if distribution=='Mtot_eta':
        datasets=dataset_generation_Mtot_eta(limits,t,num_datasets,is_torch)
    
    elif distribution=='m1_m2':
        datasets=dataset_generation_m1_m2(limits,t,num_datasets,is_torch)
    
    elif distribution=='gwtc3':    
        o3_m1_params=[
            0.039,           #lambda_peak
            3.40,            #alpha
            5.08,            #m_min
            4.83,            #delta_m
            86.85,           #m_max
            33.73,           #mu
            3.56,            #sigma
        ]
        o3_q_params=[
            1.08,            #beta_q
            5.08,            #m_min
            4.83             #delta_m
        ]
        datasets=dataset_generation_gwtc3(limits,t,num_datasets,o3_m1_params,o3_q_params,is_torch)
        
    elif distribution=='gwtc4':    
        
        filename = "../data/gwtc4_pop/analyses_BBH/BBHMassSpinRedshift_BrokenPowerLawTwoPeaks_GaussianComponentSpins_PowerLawRedshift.h5"
        result = PopulationResult(fname=filename)
        keys=['alpha_1', 'alpha_2','break_mass','mpp_1','sigpp_1','mpp_2','sigpp_2','mlow_1','delta_m_1','lam_0','lam_1','mmax','beta','mlow_2','delta_m_2']
        hyperposterior_samples_pl2p = result.get_hyperparameter_samples(hyperparameters=keys)
        gwtc4_medians=[]
        
        for i in range(len(keys)):
            gwtc4_medians.append(np.quantile(hyperposterior_samples_pl2p[:,i],0.5))

        datasets=dataset_generation_gwtc4(limits,t,num_datasets,gwtc4_medians[:12],gwtc4_medians[12:],is_torch)
        
    return datasets,t,time_steps
