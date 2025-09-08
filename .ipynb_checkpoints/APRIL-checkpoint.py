import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from scipy.integrate import odeint
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from IPython.display import clear_output
from tqdm import tqdm
import time
import os
import pandas as pd
import json
import random
import sys
import math
sys.stdout.reconfigure(line_buffering=True)
os.environ['CUDA_LAUNCH_BLOCKING']="1"
os.environ['TORCH_USE_CUDA_DSA'] = "1"

def set_data_seed(s):
    torch.cuda.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    return s

def set_train_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)
    gen.manual_seed(s)
    return s

repetitions_data=1
repetitions_train=5

for num_datasets_idx,num_datasets in enumerate([1000,2000,5000]):
    for batch_size_idx,batch_size in enumerate([16,32,64]):
        for rep_data in range(1,repetitions_data+1):
            for rep_train in range(1,repetitions_train+1):
                
                dataset_seed=set_data_seed(rep_data)
                torch.use_deterministic_algorithms(True)
                

                #torch.set_deterministic(True)
                pd.set_option('display.float_format', '{:.16f}'.format)
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                #print("Using device:", device)

                torch.set_default_device(device)

                G = 6.67e-11      # Gravitational constant (SI)
                Msun = 1.99e30    # Solar mass (kg)
                c = 3.0e8         # Speed of light (m/s)

                A0 = (96.0 / 5.0) * (np.pi ** (8.0 / 3.0)) * ((G * Msun / c**3) ** (5.0 / 3.0))
                A0_torch = torch.tensor(A0, dtype=torch.float32, device=device)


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


                def get_lr(optimizer):
                    for param_group in optimizer.param_groups:
                        return param_group['lr']


                def eta(m1, m2):
                    return m1*m2/(m1+m2)**2
                def Mtot(m1, m2):
                    return m1+m2
                def Mchirp(m1, m2):
                    return Mtot(m1, m2)*eta(m1, m2)**(3./5.)
                def MchirpEMTOT(eta, Mtot):
                    return Mtot*eta**(3./5.)


                def custom_spacing(minV, maxV, order, n_points):
                    return maxV*np.linspace(minV, 1, n_points)**order

                def masses_from_chirp_tot(Mchirp, Mtot):

                    eta = (Mchirp / Mtot) ** (5/3)
                    
                    if not (0 < eta <= 0.25):
                        raise ValueError("Computed eta is out of the physical range (0, 0.25]. Check input values.")

                    # m1>m2
                    sqrt_term = np.sqrt(1 - 4 * eta)
                    m1 = 0.5 * Mtot * (1 + sqrt_term)
                    m2 = 0.5 * Mtot * (1 - sqrt_term)

                    return m1, m2

                def transform_frequency_array_to_image_matrix(
                    f,
                    x_min=0,
                    x_max=0.3,
                    num_dense_points=1000,
                    num_samples=500000,
                    noise_std_x=0.01,
                    noise_std_y=0.01,
                    noise_level=0,
                    nbins=200,
                    density_power=0.5,   # <1 biases sampling toward x_max 
                    global_y_max=None,
                    y_margin=0.,
                    pl=0
                ):
                    original_x = np.linspace(x_min, x_max, len(f))
                    
                    u = np.linspace(0, 1, num_dense_points)
                    dense_x = x_min + (x_max - x_min) * (u ** density_power)
                    f_dense = np.interp(dense_x, original_x, f)
                    
                    num_samples_per_point = num_samples // num_dense_points
                    x_repeated = np.repeat(dense_x, num_samples_per_point)
                    f_repeated = np.repeat(f_dense, num_samples_per_point)
                    
                    x_noisy = np.random.normal(loc=x_repeated, scale=noise_std_x)
                    f_noisy = np.random.normal(loc=f_repeated, scale=noise_std_y)
                    
                    valid = (x_noisy > 0) & (f_noisy > 0)
                    x_noisy = x_noisy[valid]
                    f_noisy = f_noisy[valid]
                    
                    if global_y_max is not None:
                        y_max = global_y_max
                    else:
                        y_max = f_noisy.max() * (1 + y_margin)
                    
                    x_bins = np.linspace(x_min, x_max, nbins)
                    y_bins = np.linspace(20, y_max, nbins)
                    
                    hist, x_edges, y_edges = np.histogram2d(x_noisy, f_noisy, bins=[x_bins, y_bins], density=True)
                    image_matrix = hist.T  # Transpose so that x is horizontal.
                    
                    background_noise = np.random.rand(*image_matrix.shape) * noise_level
                    noisy_image_matrix = image_matrix + background_noise
                    if pl==1:
                        plt.figure(figsize=(8, 6))
                        plt.imshow(noisy_image_matrix, origin="lower", aspect="auto",
                                extent=[x_min, x_max, y_bins[0], y_bins[-1]], cmap="magma")
                        plt.colorbar(label="Density")
                        plt.xlabel("x")
                        plt.ylabel("f")
                        plt.title("Noisy Density Image Matrix")
                        plt.close()
                    
                    return noisy_image_matrix, x_edges, y_edges


                #batch_size=32
                val_split=0.2
                test_split=0.1



                #m_min=20.
                #m_max=50.
                eta_min_gen=0.1
                eta_max_gen=0.25
                Mtot_min_gen=40.
                Mtot_max_gen=100.
                is_torch=False

                time_steps = int(4096*0.01)-int(4096*0.01%4)
                factor=1.
                dim=int(time_steps/factor)  # MUST BE DIVISIBLE BY 4
                thickness=False


                ### Masses and f generation

                t = np.linspace(0., -0.01, time_steps)
                datasets = []
                for _ in range(num_datasets):
                    #m1 = np.random.uniform(m_min, m_max)
                    #m2 = np.random.uniform(m_min, m_max)
                    #if m1<m2:
                    #    m1_c=cp.copy(m1)
                    #    m2_c=cp.copy(m2)
                    #    m1=m2_c
                    #    m2=m1_c
                    #Mtot = m1+m2
                    #Mc = (m1*m2)**0.6/(m1+m2)**0.2
                    #eta = m1*m2/(m1+m2)**2.
                    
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

                plt.plot(t,f)
                plt.xlabel('Time to coalescence [s]')
                plt.ylabel('Frequency [s]')
                plt.grid()
                plt.tight_layout()
                plt.close()

                #print(m1,m2,Mc,Mtot,eta)

                f_list = [data['f'] for data in datasets]
                df_Newt_list = [data['df_Newt'] for data in datasets]
                df_corr_list = [data['df_corr'] for data in datasets]
                m1_list = [data['m1'] for data in datasets]
                m2_list = [data['m2'] for data in datasets]
                Mc_list = [data['Mc'] for data in datasets]
                Mtot_list = [data['Mtot'] for data in datasets]
                eta_list = [data['eta'] for data in datasets]

                f_array = np.array(f_list, dtype=np.float32)
                df_Newt_array = np.array(df_Newt_list, dtype=np.float32)
                df_corr_array = np.array(df_corr_list, dtype=np.float32)
                m1_array = np.array(m1_list, dtype=np.float32)
                m2_array = np.array(m2_list, dtype=np.float32)
                Mc_array = np.array(Mc_list, dtype=np.float32)
                Mtot_array = np.array(Mtot_list, dtype=np.float32)
                eta_array = np.array(eta_list, dtype=np.float32)
                t_array=t.copy()

                t_tensor = torch.tensor(t_array, dtype=torch.float32)
                f_tensor = torch.tensor(f_array, dtype=torch.float32).to(device)
                df_Newt_tensor = torch.tensor(df_Newt_array, dtype=torch.float32).to(device)
                df_corr_tensor = torch.tensor(df_corr_array, dtype=torch.float32).to(device)
                m1_tensor = torch.tensor(m1_array, dtype=torch.float32).unsqueeze(1).to(device)
                m2_tensor = torch.tensor(m2_array, dtype=torch.float32).unsqueeze(1).to(device)
                Mc_tensor = torch.tensor(Mc_array, dtype=torch.float32).unsqueeze(1).to(device)
                Mtot_tensor = torch.tensor(Mtot_array, dtype=torch.float32).unsqueeze(1).to(device)
                eta_tensor = torch.tensor(eta_array, dtype=torch.float32).unsqueeze(1).to(device)


                t_tensor=torch.flip(t_tensor, dims=[0])
                f_tensor=torch.flip(f_tensor, dims=[1])
                df_Newt_tensor=torch.flip(df_Newt_tensor, dims=[1])
                df_corr_tensor=torch.flip(df_corr_tensor, dims=[1])


                t_min = torch.min(t_tensor)
                t_max = torch.max(t_tensor)
                f_min = torch.min(f_tensor)
                f_max = torch.max(f_tensor)
                m1_min = torch.min(m1_tensor)
                m1_max = torch.max(m1_tensor)
                m2_min = torch.min(m2_tensor)
                m2_max = torch.max(m2_tensor)
                Mchirp_min = torch.min(Mc_tensor)
                Mchirp_max = torch.max(Mc_tensor)
                Mtot_min = torch.min(Mtot_tensor)
                Mtot_max = torch.max(Mtot_tensor)
                eta_min = torch.min(eta_tensor)
                eta_max = torch.max(eta_tensor)

                test_size = int(test_split * len(f_tensor))
                val_size = int(val_split * len(f_tensor))
                train_size = len(f_tensor) - test_size - val_size
                indices = torch.randperm(len(f_tensor))
                train_indices = indices[:train_size]
                val_indices = indices[train_size:train_size+val_size]
                test_indices = indices[train_size+val_size:]

                f_train = f_tensor[train_indices]
                df_Newt_train = df_Newt_tensor[train_indices]
                df_corr_train = df_corr_tensor[train_indices]
                m1_train = m1_tensor[train_indices]
                m2_train = m2_tensor[train_indices]
                Mc_train = Mc_tensor[train_indices]
                Mtot_train = Mtot_tensor[train_indices]
                eta_train = eta_tensor[train_indices]

                f_val = f_tensor[val_indices]
                df_Newt_val = df_Newt_tensor[val_indices]
                df_corr_val = df_corr_tensor[val_indices]
                m1_val = m1_tensor[val_indices]
                m2_val = m2_tensor[val_indices]
                Mc_val = Mc_tensor[val_indices]
                Mtot_val = Mtot_tensor[val_indices]
                eta_val = eta_tensor[val_indices]

                f_test = f_tensor[test_indices]
                df_Newt_test = df_Newt_tensor[test_indices]
                df_corr_test = df_corr_tensor[test_indices]
                m1_test = m1_tensor[test_indices]
                m2_test = m2_tensor[test_indices]
                Mc_test = Mc_tensor[test_indices]
                Mtot_test = Mtot_tensor[test_indices]
                eta_test = eta_tensor[test_indices]



                train_dataset = TensorDataset(f_train, df_Newt_train, df_corr_train, m1_train, m2_train, Mc_train, Mtot_train, eta_train)
                val_dataset = TensorDataset(f_val, df_Newt_val, df_corr_val, m1_val, m2_val, Mc_val, Mtot_val, eta_val)
                test_dataset = TensorDataset(f_test, df_Newt_test, df_corr_test, m1_test, m2_test, Mc_test, Mtot_test, eta_test)

                #def seed_worker(worker_id):
                #    worker_seed = torch.initial_seed() % 2**32
                #    np.random.seed(worker_seed)
                #    random.seed(worker_seed)

                #num_workers=0

                gen=torch.Generator(device=device)
                #gen.manual_seed(10)
                train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,generator=gen)
                val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,generator=gen)
                test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,generator=gen)

                #print(f'Number of samples for each signal: {time_steps}\nt_min\t\t= {t_min:.3f} s,\t\tt_max\t\t= {t_max:.3f} s\nf_min\t\t= {f_min:.3f} Hz,\t\tf_max\t\t= {f_max:.3f} Hz\nm1_min\t\t= {m1_min:.3f} M_sun,\t\tm1_max\t\t= {m1_max:.3f} M_sun\nm2_min\t\t= {m2_min:.3f} M_sun,\t\tm2_max\t\t= {m2_max:.3f} M_sun\nMchirp_min\t\t= {Mchirp_min:.3f} M_sun,\t\tMchirp_max\t\t= {Mchirp_max:.3f} M_sun\nMtot_min\t= {Mtot_min:.3f} M_sun,\t\tMtot_max\t= {Mtot_max:.3f} M_sun\neta_min\t\t= {eta_min:.3f},\t\teta_max\t\t= {eta_max:.3f}')


                path='./'
                directory='datasets'
                path=os.path.join(path, directory)
                if os.path.isdir(path)==False:
                    os.mkdir(path)


                f_dataframe = pd.DataFrame(f_array)
                f_dataframe.to_csv(os.path.join(path, 'frequencies.csv'),index=False,header=True)
                df_Newt_dataframe = pd.DataFrame(df_Newt_array)
                df_Newt_dataframe.to_csv(os.path.join(path, 'df_Newt.csv'),index=False,header=True)
                df_corr_dataframe = pd.DataFrame(df_corr_array)
                df_corr_dataframe.to_csv(os.path.join(path, 'df_correction.csv'),index=False,header=True)
                masses_dataframe = pd.DataFrame({'m1':m1_array,'m2':m2_array,'Mc':Mc_array,'Mtot':Mtot_array,'eta':eta_array})
                masses_dataframe.to_csv(os.path.join(path, 'masses.csv'),index=False,header=True)

                #print(f'\nData saved in {path}')


                class PINNGraPE_NN(nn.Module):
                    def __init__(self, time_steps):
                        super(PINNGraPE_NN, self).__init__()
                        self.fc1 = nn.Linear(time_steps, 2048)
                        self.fc2 = nn.Linear(2048, 1024)
                        self.fc3 = nn.Linear(1024, 512)
                        self.fc4 = nn.Linear(512, 256)
                        self.fc5 = nn.Linear(256, 128)
                        self.fc6 = nn.Linear(128, 64)
                        self.fc7 = nn.Linear(64, 32)
                        self.fc8 = nn.Linear(32, 3)
                        self.relu = nn.ReLU()
                        
                    def forward(self, f_input):
                        x = self.fc1(f_input)
                        x = self.relu(x)
                        x = self.fc2(x)
                        x = self.relu(x)
                        x = self.fc3(x)
                        x = self.relu(x)
                        x = self.fc4(x)
                        x = self.relu(x)
                        x = self.fc5(x)
                        x = self.relu(x)
                        x = self.fc6(x)
                        x = self.relu(x)
                        x = self.fc7(x)
                        x = self.relu(x)
                        x = self.fc8(x)
                        x = torch.sigmoid(x)
                        return x[:, 0].unsqueeze(1), x[:, 1].unsqueeze(1), x[:, 2].unsqueeze(1)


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


                is_torch=True

                m1_min = m1_tensor.min(dim=0)[0]  
                m1_max = m1_tensor.max(dim=0)[0]  
                m2_min = m2_tensor.min(dim=0)[0]  
                m2_max = m2_tensor.max(dim=0)[0]  
                # #print(m1_min, m1_max, m2_min, m2_max)

                num_epochs = 10000

                factors = [
                        [0,0,0,1],
                        [0,0,1,0],
                        [0,0,1,1],
                        [0,1,0,0],
                        [0,1,0,1],
                        [0,1,1,0],
                        [0,1,1,1],
                        [1,0,0,0],
                        [1,0,0,1],
                        [1,0,1,0],
                        [1,0,1,1],
                        [1,1,0,0],
                        [1,1,0,1],
                        [1,1,1,0],
                        [1,1,1,1],
                ]
                    
                best_losses_train_collection=[]
                best_losses_val_collection=[]
                epochs_needed_collection=[]
                time_needed_collection=[]
                final_accuracy_collection=[]
                
                eta_losses_means=[]
                Mtot_losses_means=[]
                Mchirp_losses_means=[]
                m1_losses_means=[]
                m2_losses_means=[]
                sum_losses_means=[]
                total_epochs=[]
                total_time=[]
                final_lr=[]
                
                train_losses_global=[]
                val_losses_global=[]
                epochs_global=[]
                
                final_train_losses=[]
                final_val_losses=[]

                it=0
                for fac0, fac1,fac2,fac3 in factors:
                    it+=1
                    
                    print(f'D = {num_datasets}, B = {batch_size}, Data seed = {rep_data}, Train seed = {rep_train}, Run = {it}/15')

                    train_seed=set_train_seed(rep_train)

                    start=time.time()
                    
                    model = PINNGraPE_NN(time_steps).to(device)
                    
                    optimizer = optim.Adam(model.parameters(), lr=1e-3)
                    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=200)
                    mse_loss = nn.MSELoss()
                    L1_loss_nored = nn.L1Loss(reduction='none')
                    
                    loss_chirp_tot = ChirpMassConstraintLoss(weight=10.0) 
                
                    
                    
                    
                    best_train_losses=[float('inf'),float('inf'),float('inf'),float('inf'),float('inf'),float('inf'),float('inf'),float('inf'),float('inf'),float('inf'),float('inf'),float('inf')]#,float('inf')]
                    best_val_losses=[float('inf'),float('inf'),float('inf'),float('inf'),float('inf'),float('inf'),float('inf'),float('inf'),float('inf'),float('inf'),float('inf'),float('inf')]#,float('inf')]
                
                    train_losses=[[],[],[],[],[],[],[],[],[],[],[],[]]#,[]]
                    val_losses=[[],[],[],[],[],[],[],[],[],[],[],[]]#,[]]
                
                        
                    path='./'
                    directory='models_and_plots'
                    path=os.path.join(path, directory)
                    if os.path.isdir(path)==False:
                        os.mkdir(path)
                    
                    directory='multirep_long_exp_denorm'
                    path=os.path.join(path, directory)
                    if os.path.isdir(path)==False:
                        os.mkdir(path)
                    
                    directory=f'data{num_datasets}_batch{batch_size}'
                    path=os.path.join(path, directory)
                    if os.path.isdir(path)==False:
                        os.mkdir(path)
                    
                    directory=f'repdata{rep_data}_reptrain{rep_train}'
                    path=os.path.join(path, directory)
                    if os.path.isdir(path)==False:
                        os.mkdir(path)
                    
                    directory=f'targ{fac0}_df{fac1}_phys{fac2}_alg{fac3}'
                    path=os.path.join(path, directory)
                    if os.path.isdir(path)==False:
                        os.mkdir(path)
                    
                    for epoch in range(num_epochs):
                        
                        model.train()
                        
                        epoch_loss             = 0.0
                        epoch_df_Newt          = 0.0
                        epoch_df_corr          = 0.0
                        epoch_phys_eta         = 0.0
                        epoch_phys_Mtot        = 0.0
                        epoch_phys_Mchirp      = 0.0
                        epoch_alg_eta          = 0.0
                        epoch_alg_Mtot         = 0.0
                        epoch_alg_Mchirp       = 0.0
                        epoch_eta              = 0.0
                        epoch_Mtot             = 0.0
                        epoch_Mchirp           = 0.0
                        epoch_constraint       = 0.0
                        epoch_val_loss        = 0.0
                        epoch_val_df_Newt     = 0.0
                        epoch_val_df_corr     = 0.0
                        epoch_val_phys_eta    = 0.0
                        epoch_val_phys_Mtot   = 0.0
                        epoch_val_phys_Mchirp = 0.0
                        epoch_val_alg_eta     = 0.0
                        epoch_val_alg_Mtot    = 0.0
                        epoch_val_alg_Mchirp  = 0.0
                        epoch_val_eta         = 0.0
                        epoch_val_Mtot        = 0.0
                        epoch_val_Mchirp      = 0.0
                        epoch_val_constraint  = 0.0
                
                        
                        for f_array, df_Newt_batch, df_corr_batch, m1_batch, m2_batch, Mchirp_batch, Mtot_batch, eta_batch in train_loader:
                            optimizer.zero_grad()
                                            
                            Mtot_norm, Mchirp_norm, eta_norm = model(f_array)
                        
                            # Denormalize
                            Mtot_pred   = Mtot_norm * (Mtot_max - Mtot_min) + Mtot_min
                            eta_pred    = eta_norm  * (eta_max  - eta_min)  + eta_min
                            Mchirp_pred = Mchirp_norm * (Mchirp_max - Mchirp_min) + Mchirp_min

                            df_Newt_pred=dfdt_Newt(time_steps, f_array, Mchirp_pred, is_torch)
                            df_corr_pred=dfdt_correction(time_steps, f_array, Mtot_pred, eta_pred, is_torch)
                            
                            df_Newt_loss=mse_loss(df_Newt_pred, df_Newt_batch)
                            df_corr_loss=mse_loss(df_corr_pred, df_corr_batch)
                            
                            df_loss = 1e-6*df_Newt_loss \
                                    + 1e4*df_corr_loss
                    
                            eta_alg=(Mchirp_pred/Mtot_pred)**(5./3.)
                            Mtot_alg=Mchirp_pred/(eta_pred**(3./5.))
                            Mchirp_alg=MchirpEMTOT(eta_pred, Mtot_pred)
                            
                            physics_eta_loss = mse_loss(eta_alg, eta_pred)
                            physics_Mtot_loss = mse_loss(Mtot_pred, Mtot_alg)
                            physics_Mchirp_loss = mse_loss(Mchirp_pred, Mchirp_alg)
                                    
                            physics_loss =  physics_eta_loss \
                                            + physics_Mtot_loss \
                                            + physics_Mchirp_loss
                    
                            eta_loss    = mse_loss(eta_batch, eta_pred)
                            Mtot_loss   = mse_loss(Mtot_batch, Mtot_pred)
                            Mchirp_loss = mse_loss(Mchirp_batch, Mchirp_pred)
                            #constraint_loss = loss_chirp_tot(Mchirp_pred, Mtot_pred)
                    
                            target_loss = eta_loss \
                                        + Mtot_loss \
                                        + Mchirp_loss
                    
                            algebric_eta_loss = mse_loss(eta_alg, eta_batch)
                            algebric_Mtot_loss = mse_loss(Mtot_batch, Mtot_alg)
                            algebric_Mchirp_loss = mse_loss(Mchirp_batch, Mchirp_alg)
                    
                            algebric_loss = algebric_eta_loss \
                                            + algebric_Mtot_loss \
                                            + algebric_Mchirp_loss

                            #penalty_eta_high=torch.mean(torch.relu(eta_pred-0.25)**2.)
                            
                            loss =   fac0 * target_loss \
                                + fac1 * df_loss \
                                + fac2 * physics_loss \
                                + fac3 * algebric_loss 
                                #+ fac4 * penalty_eta_high
                            
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)
                            optimizer.step()
                            
                            epoch_loss        += loss.item()
                            epoch_df_Newt     += df_Newt_loss.item()
                            epoch_df_corr     += df_corr_loss.item()
                            epoch_phys_eta    += physics_eta_loss.item()
                            epoch_phys_Mtot   += physics_Mtot_loss.item()
                            epoch_phys_Mchirp += physics_Mchirp_loss.item()
                            epoch_alg_eta     += algebric_eta_loss.item()
                            epoch_alg_Mtot    += algebric_Mtot_loss.item()
                            epoch_alg_Mchirp  += algebric_Mchirp_loss.item()
                            epoch_eta         += eta_loss.item()
                            epoch_Mtot        += Mtot_loss.item()
                            epoch_Mchirp      += Mchirp_loss.item()
                            #epoch_constraint  += penalty_eta_high.item()
                            
                        with torch.no_grad():
                            model.eval()
                            
                            for f_array, df_Newt_batch, df_corr_batch, m1_batch, m2_batch, Mchirp_batch, Mtot_batch, eta_batch in val_loader:
                                                
                                Mtot_norm, Mchirp_norm, eta_norm = model(f_array)
                            
                                # Denormalize
                                Mtot_pred   = Mtot_norm * (Mtot_max - Mtot_min) + Mtot_min
                                eta_pred    = eta_norm  * (eta_max  - eta_min)  + eta_min
                                Mchirp_pred = Mchirp_norm * (Mchirp_max - Mchirp_min) + Mchirp_min

                                df_Newt_pred=dfdt_Newt(time_steps, f_array, Mchirp_pred, is_torch)
                                df_corr_pred=dfdt_correction(time_steps, f_array, Mtot_pred, eta_pred, is_torch)
                                
                                df_Newt_loss=mse_loss(df_Newt_pred, df_Newt_batch)
                                df_corr_loss=mse_loss(df_corr_pred, df_corr_batch)
                                
                                df_loss = 1e-6*df_Newt_loss \
                                        + 1e4*df_corr_loss
                        
                                eta_alg=(Mchirp_pred/Mtot_pred)**(5./3.)
                                Mtot_alg=Mchirp_pred/(eta_pred**(3./5.))
                                Mchirp_alg=MchirpEMTOT(eta_pred, Mtot_pred)
                                
                                physics_eta_loss = mse_loss(eta_alg, eta_pred)
                                physics_Mtot_loss = mse_loss(Mtot_pred, Mtot_alg)
                                physics_Mchirp_loss = mse_loss(Mchirp_pred, Mchirp_alg)
                                        
                                physics_loss =  physics_eta_loss \
                                                + physics_Mtot_loss \
                                                + physics_Mchirp_loss
                        
                                eta_loss    = mse_loss(eta_batch, eta_pred)
                                Mtot_loss   = mse_loss(Mtot_batch, Mtot_pred)
                                Mchirp_loss = mse_loss(Mchirp_batch, Mchirp_pred)
                                #constraint_loss = loss_chirp_tot(Mchirp_pred, Mtot_pred)
                        
                                target_loss = eta_loss \
                                            + Mtot_loss \
                                            + Mchirp_loss
                        
                                algebric_eta_loss = mse_loss(eta_alg, eta_batch)
                                algebric_Mtot_loss = mse_loss(Mtot_batch, Mtot_alg)
                                algebric_Mchirp_loss = mse_loss(Mchirp_batch, Mchirp_alg)
                        
                                algebric_loss = algebric_eta_loss \
                                                + algebric_Mtot_loss \
                                                + algebric_Mchirp_loss
                                        
                                #penalty_eta_high=torch.mean(torch.relu(eta_pred-0.25)**2.)
                                
                                loss =   fac0 * target_loss \
                                    + fac1 * df_loss \
                                    + fac2 * physics_loss \
                                    + fac3 * algebric_loss 
                                    #+ fac4 * penalty_eta_high
                                
                                epoch_val_loss        += loss.item()
                                epoch_val_df_Newt     += df_Newt_loss.item()
                                epoch_val_df_corr     += df_corr_loss.item()
                                epoch_val_phys_eta    += physics_eta_loss.item()
                                epoch_val_phys_Mtot   += physics_Mtot_loss.item()
                                epoch_val_phys_Mchirp += physics_Mchirp_loss.item()
                                epoch_val_alg_eta     += algebric_eta_loss.item()
                                epoch_val_alg_Mtot    += algebric_Mtot_loss.item()
                                epoch_val_alg_Mchirp  += algebric_Mchirp_loss.item()
                                epoch_val_eta         += eta_loss.item()
                                epoch_val_Mtot        += Mtot_loss.item()
                                epoch_val_Mchirp      += Mchirp_loss.item()
                                #epoch_val_constraint  += penalty_eta_high.item()
                            
                        scheduler.step(epoch_val_loss / len(val_loader))
                        current_lr = scheduler.get_last_lr()[0]
                    
                        
                        train_losses[0].append(epoch_loss)
                        train_losses[1].append(epoch_df_Newt)
                        train_losses[2].append(epoch_df_corr)
                        train_losses[3].append(epoch_phys_eta)
                        train_losses[4].append(epoch_phys_Mtot)
                        train_losses[5].append(epoch_phys_Mchirp)
                        train_losses[6].append(epoch_alg_eta)
                        train_losses[7].append(epoch_alg_Mtot)
                        train_losses[8].append(epoch_alg_Mchirp)
                        train_losses[9].append(epoch_eta)
                        train_losses[10].append(epoch_Mtot)
                        train_losses[11].append(epoch_Mchirp)
                        #train_losses[12].append(epoch_constraint)
                    
                        val_losses[0].append(epoch_val_loss)
                        val_losses[1].append(epoch_val_df_Newt)
                        val_losses[2].append(epoch_val_df_corr)
                        val_losses[3].append(epoch_val_phys_eta)
                        val_losses[4].append(epoch_val_phys_Mtot)
                        val_losses[5].append(epoch_val_phys_Mchirp)
                        val_losses[6].append(epoch_val_alg_eta)
                        val_losses[7].append(epoch_val_alg_Mtot)
                        val_losses[8].append(epoch_val_alg_Mchirp)
                        val_losses[9].append(epoch_val_eta)
                        val_losses[10].append(epoch_val_Mtot)
                        val_losses[11].append(epoch_val_Mchirp)
                        #val_losses[12].append(epoch_val_constraint)

                        
                        
                        for i in range(len(train_losses)):
                            train_losses[i][-1]/=len(train_loader)
                            best_train_losses[i]=min(best_train_losses[i],train_losses[i][-1])
                        for i in range(len(val_losses)):
                            val_losses[i][-1]/=len(val_loader)
                            best_val_losses[i]=min(best_val_losses[i],val_losses[i][-1])
                    
                        end=time.time()
                        
                        #print("=" * 70)
                        #print('')
                        #print(num_datasets,batch_size,rep_data,rep_train)
                        #print(f" Rep {rep_data}/{repetitions_data}\tRun {it}/15\tEpoch [{epoch+1}/{num_epochs}]\tLR: {current_lr:.1e}\tTime: {(end-start):6f}")
                        #print(f" Loss factors: target:     {fac0}")
                        #print(f"               df:         {fac1}")
                        #print(f"               physics:    {fac2}")
                        #print(f"               algebric:   {fac3}")
                        ##print(f"               constraint: {fac4}")
                        #print("-" * 70)
                        #print(f" Training Loss:            {train_losses[0][-1]:.6f}  (Best: {best_train_losses[0]:.6f})")
                        #print(f"   ├── df Newt Loss:       {train_losses[1][-1]:.6f}  (Best: {best_train_losses[1]:.6f})")
                        #print(f"   ├── df corr Loss:       {train_losses[2][-1]:.6f}  (Best: {best_train_losses[2]:.6f})")
                        #print(f"   ├── phys eta Loss:      {train_losses[3][-1]:.6f}  (Best: {best_train_losses[3]:.6f})")
                        #print(f"   ├── phys Mtot Loss:     {train_losses[4][-1]:.6f}  (Best: {best_train_losses[4]:.6f})")
                        #print(f"   ├── phys Mchirp Loss:   {train_losses[5][-1]:.6f}  (Best: {best_train_losses[5]:.6f})")
                        #print(f"   ├── alg eta Loss:       {train_losses[6][-1]:.6f}  (Best: {best_train_losses[6]:.6f})")
                        #print(f"   ├── alg Mtot Loss:      {train_losses[7][-1]:.6f}  (Best: {best_train_losses[7]:.6f})")
                        #print(f"   ├── alg Mchirp Loss:    {train_losses[8][-1]:.6f}  (Best: {best_train_losses[8]:.6f})")
                        #print(f"   ├── eta Loss:           {train_losses[9][-1]:.6f}  (Best: {best_train_losses[9]:.6f})")
                        #print(f"   ├── Mtot Loss:          {train_losses[10][-1]:.6f}  (Best: {best_train_losses[10]:.6f})")
                        #print(f"   ├── Mchirp Loss:        {train_losses[11][-1]:.6f}  (Best: {best_train_losses[11]:.6f})")
                        ##print(f"   ├── Constraint Loss:    {train_losses[12][-1]:.6f}  (Best: {best_train_losses[12]:.6f})")
                        #print("-" * 70)
                        #print(f" Validation Loss:          {val_losses[0][-1]:.6f}  (Best: {best_val_losses[0]:.6f})")
                        #print(f"   ├── df Newt Loss:       {val_losses[1][-1]:.6f}  (Best: {best_val_losses[1]:.6f})")
                        #print(f"   ├── df corr Loss:       {val_losses[2][-1]:.6f}  (Best: {best_val_losses[2]:.6f})")
                        #print(f"   ├── phys eta Loss:      {val_losses[3][-1]:.6f}  (Best: {best_val_losses[3]:.6f})")
                        #print(f"   ├── phys Mtot Loss:     {val_losses[4][-1]:.6f}  (Best: {best_val_losses[4]:.6f})")
                        #print(f"   ├── phys Mchirp Loss:   {val_losses[5][-1]:.6f}  (Best: {best_val_losses[5]:.6f})")
                        #print(f"   ├── alg eta Loss:       {val_losses[6][-1]:.6f}  (Best: {best_val_losses[6]:.6f})")
                        #print(f"   ├── alg Mtot Loss:      {val_losses[7][-1]:.6f}  (Best: {best_val_losses[7]:.6f})")
                        #print(f"   ├── alg Mchirp Loss:    {val_losses[8][-1]:.6f}  (Best: {best_val_losses[8]:.6f})")
                        #print(f"   ├── eta Loss:           {val_losses[9][-1]:.6f}  (Best: {best_val_losses[9]:.6f})")
                        #print(f"   ├── Mtot Loss:          {val_losses[10][-1]:.6f}  (Best: {best_val_losses[10]:.6f})")
                        #print(f"   ├── Mchirp Loss:        {val_losses[11][-1]:.6f}  (Best: {best_val_losses[11]:.6f})")
                        ##print(f"   ├── Constraint Loss:    {val_losses[12][-1]:.6f}  (Best: {best_val_losses[12]:.6f})")
                        #print("=" * 70)
                
                        if current_lr<1e-7:
                            break
                    
                    print(f'Epochs: {epoch+1}, Time {end-start} s, contains nan: {torch.isnan(torch.tensor(train_losses)).any().item()}.\n')
                    with open(os.path.join(path, "output.txt"), "w") as f:
                        print("=" * 70, file=f)
                    with open(os.path.join(path, "output.txt"), "a") as f:
                        print(f" Epoch [{epoch+1}/{num_epochs}]\tLR: {current_lr:.1e}\tTime: {(end-start):6f}", file=f)
                        print(f" Loss factors: target:     {fac0}", file=f)
                        print(f"               df:         {fac1}", file=f)
                        print(f"               physics:    {fac2}", file=f)
                        print(f"               algebric:   {fac3}", file=f)
                        #print(f"               constraint: {fac4}", file=f)
                        print("-" * 70, file=f)
                        print(f" Training Loss:            {train_losses[0][-1]:.6f}  (Best: {best_train_losses[0]:.6f})", file=f)
                        print(f"   ├── df Newt Loss:       {train_losses[1][-1]:.6f}  (Best: {best_train_losses[1]:.6f})", file=f)
                        print(f"   ├── df corr Loss:       {train_losses[2][-1]:.6f}  (Best: {best_train_losses[2]:.6f})", file=f)
                        print(f"   ├── phys eta Loss:      {train_losses[3][-1]:.6f}  (Best: {best_train_losses[3]:.6f})", file=f)
                        print(f"   ├── phys Mtot Loss:     {train_losses[4][-1]:.6f}  (Best: {best_train_losses[4]:.6f})", file=f)
                        print(f"   ├── phys Mchirp Loss:   {train_losses[5][-1]:.6f}  (Best: {best_train_losses[5]:.6f})", file=f)
                        print(f"   ├── alg eta Loss:       {train_losses[6][-1]:.6f}  (Best: {best_train_losses[6]:.6f})", file=f)
                        print(f"   ├── alg Mtot Loss:      {train_losses[7][-1]:.6f}  (Best: {best_train_losses[7]:.6f})", file=f)
                        print(f"   ├── alg Mchirp Loss:    {train_losses[8][-1]:.6f}  (Best: {best_train_losses[8]:.6f})", file=f)
                        print(f"   ├── eta Loss:           {train_losses[9][-1]:.6f}  (Best: {best_train_losses[9]:.6f})", file=f)
                        print(f"   ├── Mtot Loss:          {train_losses[10][-1]:.6f}  (Best: {best_train_losses[10]:.6f})", file=f)
                        print(f"   ├── Mchirp Loss:        {train_losses[11][-1]:.6f}  (Best: {best_train_losses[11]:.6f})", file=f)
                        #print(f"   ├── Constraint Loss:    {train_losses[12][-1]:.6f}  (Best: {best_train_losses[12]:.6f})", file=f)
                        print("-" * 70, file=f)
                        print(f" Validation Loss:          {val_losses[0][-1]:.6f}  (Best: {best_val_losses[0]:.6f})", file=f)
                        print(f"   ├── df Newt Loss:       {val_losses[1][-1]:.6f}  (Best: {best_val_losses[1]:.6f})", file=f)
                        print(f"   ├── df corr Loss:       {val_losses[2][-1]:.6f}  (Best: {best_val_losses[2]:.6f})", file=f)
                        print(f"   ├── phys eta Loss:      {val_losses[3][-1]:.6f}  (Best: {best_val_losses[3]:.6f})", file=f)
                        print(f"   ├── phys Mtot Loss:     {val_losses[4][-1]:.6f}  (Best: {best_val_losses[4]:.6f})", file=f)
                        print(f"   ├── phys Mchirp Loss:   {val_losses[5][-1]:.6f}  (Best: {best_val_losses[5]:.6f})", file=f)
                        print(f"   ├── alg eta Loss:       {val_losses[6][-1]:.6f}  (Best: {best_val_losses[6]:.6f})", file=f)
                        print(f"   ├── alg Mtot Loss:      {val_losses[7][-1]:.6f}  (Best: {best_val_losses[7]:.6f})", file=f)
                        print(f"   ├── alg Mchirp Loss:    {val_losses[8][-1]:.6f}  (Best: {best_val_losses[8]:.6f})", file=f)
                        print(f"   ├── eta Loss:           {val_losses[9][-1]:.6f}  (Best: {best_val_losses[9]:.6f})", file=f)
                        print(f"   ├── Mtot Loss:          {val_losses[10][-1]:.6f}  (Best: {best_val_losses[10]:.6f})", file=f)
                        print(f"   ├── Mchirp Loss:        {val_losses[11][-1]:.6f}  (Best: {best_val_losses[11]:.6f})", file=f)
                        #print(f"   ├── Constraint Loss:    {val_losses[12][-1]:.6f}  (Best: {best_val_losses[12]:.6f})", file=f)
                        print("=" * 70,file=f)

                    train_losses_global.append(train_losses)
                    val_losses_global.append(val_losses)
                    epochs_global.append(epoch)
                    
                    final_train_losses.append(train_losses[0][-1])
                    final_val_losses.append(val_losses[0][-1])
                        
                    # SAVE MODEL
                    path_model=os.path.join(path, f'model_targ{fac0}_df{fac1}_phys{fac2}_alg{fac3}.pth')
                    torch.save(model, path_model)
                    
                    #print(f'\nModel saved in {path_model}')
                
                
                
                    
                    # PLOT
                        
                    model.eval()
                    test_loss = 0.0
                    losses_eta = []
                    losses_Mtot = []
                    losses_Mchirp = []
                    losses_m1 = []
                    losses_m2 = []
                    predicted_Mchirps = []
                    actual_Mchirps = []
                    predicted_Mtots = []
                    actual_Mtots = []
                    predicted_etas = []
                    actual_etas = []
                    predicted_m1s=[]
                    actual_m1s=[]
                    predicted_m2s=[]
                    actual_m2s=[]
                    with torch.no_grad():
                        for f_array, df_Newt_batch, df_corr_batch, m1_batch, m2_batch, Mchirp_batch, Mtot_batch, eta_batch in test_loader:
                            Mtot_norm, Mchirp_norm, eta_norm = model(f_array)
                            
                            # Denormalize
                            Mtot_pred   = Mtot_norm * (Mtot_max - Mtot_min) + Mtot_min
                            eta_pred    = eta_norm  * (eta_max  - eta_min)  + eta_min
                            Mchirp_pred = Mchirp_norm * (Mchirp_max - Mchirp_min) + Mchirp_min
                
                            m1_pred = Mtot_pred/2.*(1.+torch.sqrt(1.-4.*eta_pred))
                            m2_pred = Mtot_pred/2.*(1.-torch.sqrt(1.-4.*eta_pred))
                
                
                            losses_eta    += L1_loss_nored(eta_batch, eta_pred)/eta_pred
                            losses_Mtot   += L1_loss_nored(Mtot_batch, Mtot_pred)/Mtot_pred
                            losses_Mchirp += L1_loss_nored(Mchirp_batch, Mchirp_pred)/Mchirp_pred
                            losses_m1     += L1_loss_nored(m1_batch, m1_pred)/m1_pred
                            losses_m2     += L1_loss_nored(m2_batch, m2_pred)/m2_pred
                
                            
                            
                            predicted_Mchirps.append(Mchirp_pred.cpu().numpy())
                            actual_Mchirps.append(Mchirp_batch.cpu().numpy())
                            predicted_Mtots.append(Mtot_pred.cpu().numpy())
                            actual_Mtots.append(Mtot_batch.cpu().numpy())
                            predicted_etas.append(eta_pred.cpu().numpy())
                            actual_etas.append(eta_batch.cpu().numpy())
                            predicted_m1s.append(m1_pred.cpu().numpy())
                            actual_m1s.append(m1_batch.cpu().numpy())
                            predicted_m2s.append(m2_pred.cpu().numpy())
                            actual_m2s.append(m2_batch.cpu().numpy())
                    

                    eta_losses_means.append((torch.mean(torch.Tensor(losses_eta))).item())
                    Mtot_losses_means.append((torch.mean(torch.Tensor(losses_Mtot))).item())
                    Mchirp_losses_means.append((torch.mean(torch.Tensor(losses_Mchirp))).item())
                    sum_losses_means.append((torch.mean(torch.Tensor(losses_eta))).item()+(torch.mean(torch.Tensor(losses_Mtot))).item()+(torch.mean(torch.Tensor(losses_Mchirp))).item())
                    m1_losses_means.append((torch.mean(torch.Tensor(losses_m1))).item())
                    m2_losses_means.append((torch.mean(torch.Tensor(losses_m2))).item())
                    total_epochs.append(epoch+1)
                    total_time.append(end-start)
                    final_lr.append(current_lr)
                    
                    with open(os.path.join(path, "output.txt"), "a") as f:
                        print(f'\nTEST RESULTS: L1 relative differences (mean)',file=f)
                        print(f'Eta:    {eta_losses_means[-1]}     |',file=f)
                        print(f'Mtot:   {Mtot_losses_means[-1]}    + -->  {sum_losses_means[-1]}',file=f)
                        print(f'Mchirp: {Mchirp_losses_means[-1]}  |',file=f)
                        print(f'm1:     {m1_losses_means[-1]}',file=f)
                        print(f'm2:     {m2_losses_means[-1]}',file=f)
                
                    final_accuracy_collection.append(test_loss)
                    
                    predicted_Mchirps = np.concatenate(predicted_Mchirps).flatten()
                    actual_Mchirps    = np.concatenate(actual_Mchirps).flatten()
                    predicted_Mtots  = np.concatenate(predicted_Mtots).flatten()
                    actual_Mtots     = np.concatenate(actual_Mtots).flatten()
                    predicted_etas   = np.concatenate(predicted_etas).flatten()
                    actual_etas      = np.concatenate(actual_etas).flatten()
                    predicted_m1s    = np.concatenate(predicted_m1s).flatten()
                    actual_m1s       = np.concatenate(actual_m1s).flatten()
                    predicted_m2s    = np.concatenate(predicted_m2s).flatten()
                    actual_m2s       = np.concatenate(actual_m2s).flatten()

                    directory=f'mass'
                    path_mass=os.path.join(path, directory)
                    if os.path.isdir(path_mass)==False:
                        os.mkdir(path_mass)
                    
                    test_masses={
                        'eta_act':actual_etas,
                        'eta_pred':predicted_etas,
                        'Mtot_act':actual_Mtots,
                        'Mtot_pred':predicted_Mtots,
                        'Mchirp_act':actual_Mchirps,
                        'Mchirp_pred':predicted_Mchirps,
                        'm1_act':actual_m1s,
                        'm1_pred':predicted_m1s,
                        'm2_act':actual_m2s,
                        'm2_pred':predicted_m2s,
                    }

                    test_masses=pd.DataFrame(test_masses)
                    test_masses.to_csv(os.path.join(path,'test_masses.csv'), index=False)

                    #print('-'*60)
                    #print('eta (first 10 test samples):')
                    ##for i in range(min(10, len(predicted_etas))):
                        #print(f'Example {i+1:2d}: Actual eta = {actual_etas[i]:.3f}, Predicted eta = {predicted_etas[i]:.3f}')
                    plt.figure(figsize=(7, 5))
                    plt.scatter(actual_etas, predicted_etas, alpha=0.7, c='b', s=2, label='Test batch')
                    min_val = min(min(actual_etas), min(predicted_etas))
                    max_val = max(max(actual_etas), max(predicted_etas))
                    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Ideal: y=x')
                    plt.xlabel('$\hat{\eta}$')
                    plt.ylabel('$\eta_{θ}$')
                    plt.legend()
                    plt.grid(True)
                    plt.tight_layout()
                    plt.savefig(os.path.join(path_mass, 'masses_etas_plot.pdf'))
                    plt.close()
                    
                    plt.figure(figsize=(7, 5))
                    plt.scatter(actual_etas, predicted_etas-actual_etas, alpha=0.7, c='b', s=2, label='Test batch')
                    plt.xlabel('$\hat{\eta}$')
                    plt.ylabel('$\eta_{θ} - \hat{\eta}$')
                    plt.legend()
                    plt.grid(True)
                    plt.tight_layout()
                    plt.savefig(os.path.join(path_mass, 'masses_absolute_residuals_etas_plot.pdf'))
                    plt.close()

                    plt.figure(figsize=(7, 5))
                    plt.scatter(actual_etas, (predicted_etas-actual_etas)/actual_etas, alpha=0.7, c='b', s=2, label='Test batch')
                    plt.xlabel('$\hat{\eta}$')
                    plt.ylabel(r'$(\eta_{θ} - \hat{\eta})/\hat{\eta}$')
                    plt.legend()
                    plt.grid(True)
                    plt.tight_layout()
                    plt.savefig(os.path.join(path_mass, 'masses_relative_residuals_etas_plot.pdf'))
                    plt.close()

                    
                    #print('-'*60)
                    #print('eta (first 10 test samples):')
                    ##for i in range(min(10, len(predicted_etas))):
                        #print(f'Example {i+1:2d}: Actual eta = {actual_etas[i]:.3f}, Predicted eta = {predicted_etas[i]:.3f}')
                    
                    plt.figure(figsize=(7, 5))
                    plt.scatter(actual_Mtots, predicted_Mtots, alpha=0.7, c='b', s=2, label='Test batch')
                    min_val = min(min(actual_Mtots), min(predicted_Mtots))
                    max_val = max(max(actual_Mtots), max(predicted_Mtots))
                    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Ideal: y=x')
                    plt.xlabel('$\hat{M}_{tot}$')
                    plt.ylabel('$M_{tot,\,θ}$')
                    plt.legend()
                    plt.grid(True)
                    plt.tight_layout()
                    plt.savefig(os.path.join(path_mass, 'masses_Mtots_plot.pdf'))
                    plt.close()
                    
                    plt.figure(figsize=(7, 5))
                    plt.scatter(actual_Mtots, predicted_Mtots-actual_Mtots, alpha=0.7, c='b', s=2, label='Test batch')
                    plt.xlabel('$\hat{M}_{tot}$')
                    plt.ylabel('$M_{tot,\,θ} - \hat{M}_{tot}$')
                    plt.legend()
                    plt.grid(True)
                    plt.tight_layout()
                    plt.savefig(os.path.join(path_mass, 'masses_absolute_residuals_Mtots_plot.pdf'))
                    plt.close()

                    plt.figure(figsize=(7, 5))
                    plt.scatter(actual_Mtots, (predicted_Mtots-actual_Mtots)/actual_Mtots, alpha=0.7, c='b', s=2, label='Test batch')
                    plt.xlabel('$\hat{M}_{tot}$')
                    plt.ylabel(r'$(M_{tot,\,θ} - \hat{M}_{tot})/\hat{M}_{tot}$')
                    plt.legend()
                    plt.grid(True)
                    plt.tight_layout()
                    plt.savefig(os.path.join(path_mass, 'masses_relative_residuals_Mtots_plot.pdf'))
                    plt.close()

                    #print('-'*60)
                    #print('eta (first 10 test samples):')
                    ##for i in range(min(10, len(predicted_etas))):
                        #print(f'Example {i+1:2d}: Actual eta = {actual_etas[i]:.3f}, Predicted eta = {predicted_etas[i]:.3f}')
                    
                    plt.figure(figsize=(7, 5))
                    plt.scatter(actual_Mchirps, predicted_Mchirps, alpha=0.7, c='b', s=2, label='Test batch')
                    min_val = min(min(actual_Mchirps), min(predicted_Mchirps))
                    max_val = max(max(actual_Mchirps), max(predicted_Mchirps))
                    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Ideal: y=x')
                    plt.xlabel('$\hat{\mathcal{M}}$')
                    plt.ylabel('$\mathcal{M}_{θ}$')
                    plt.legend()
                    plt.grid(True)
                    plt.tight_layout()
                    plt.savefig(os.path.join(path_mass, 'masses_Mchirps_plot.pdf'))
                    plt.close()
                    
                    plt.figure(figsize=(7, 5))
                    plt.scatter(actual_Mchirps, predicted_Mchirps-actual_Mchirps, alpha=0.7, c='b', s=2, label='Test batch')
                    plt.xlabel('$\hat{\mathcal{M}}$')
                    plt.ylabel('$\mathcal{M}_{θ} - \hat{\mathcal{M}}$')
                    plt.legend()
                    plt.grid(True)
                    plt.tight_layout()
                    plt.savefig(os.path.join(path_mass, 'masses_absolute_residuals_Mchirps_plot.pdf'))
                    plt.close()

                    plt.figure(figsize=(7, 5))
                    plt.scatter(actual_Mchirps, (predicted_Mchirps-actual_Mchirps)/actual_Mchirps, alpha=0.7, c='b', s=2, label='Test batch')
                    plt.xlabel('$\hat{\mathcal{M}}$')
                    plt.ylabel(r'$(\mathcal{M}_{θ} - \hat{\mathcal{M}})/\hat{\mathcal{M}}$')
                    plt.legend()
                    plt.grid(True)
                    plt.tight_layout()
                    plt.savefig(os.path.join(path_mass, 'masses_relative_residuals_Mchirps_plot.pdf'))
                    plt.close()

                    #print('-'*60)
                    #print('eta (first 10 test samples):')
                    ##for i in range(min(10, len(predicted_etas))):
                        #print(f'Example {i+1:2d}: Actual eta = {actual_etas[i]:.3f}, Predicted eta = {predicted_etas[i]:.3f}')
                    
                    plt.figure(figsize=(7, 5))
                    plt.scatter(actual_m1s, predicted_m1s, alpha=0.7, c='b', s=2, label='Test batch')
                    min_val = min(min(actual_m1s), min(predicted_m1s))
                    max_val = max(max(actual_m1s), max(predicted_m1s))
                    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Ideal: y=x')
                    plt.xlabel('$\hat{m}_1$')
                    plt.ylabel('$m_{1,\,θ}$')
                    plt.legend()
                    plt.grid(True)
                    plt.tight_layout()
                    plt.savefig(os.path.join(path_mass, 'masses_m1s_plot.pdf'))
                    plt.close()
                    
                    plt.figure(figsize=(7, 5))
                    plt.scatter(actual_m1s, predicted_m1s-actual_m1s, alpha=0.7, c='b', s=2, label='Test batch')
                    plt.xlabel('$\hat{m}_1$')
                    plt.ylabel('$m_{1,\,θ} - \hat{m}_1$')
                    plt.legend()
                    plt.grid(True)
                    plt.tight_layout()
                    plt.savefig(os.path.join(path_mass, 'masses_absolute_residuals_m1s_plot.pdf'))
                    plt.close()

                    plt.figure(figsize=(7, 5))
                    plt.scatter(actual_m1s, (predicted_m1s-actual_m1s)/actual_m1s, alpha=0.7, c='b', s=2, label='Test batch')
                    plt.xlabel('$\hat{m}_1$')
                    plt.ylabel(r'$(m_{1,\,θ} - \hat{m}_1)/\hat{m}_1$')
                    plt.legend()
                    plt.grid(True)
                    plt.tight_layout()
                    plt.savefig(os.path.join(path_mass, 'masses_relative_residuals_m1s_plot.pdf'))
                    plt.close()

                    #print('-'*60)
                    #print('m2 (first 10 test samples):')
                    ##for i in range(min(10, len(predicted_m2s))):
                        #print(f'Example {i+1:2d}: Actual m2 = {actual_m2s[i]:.3f}, Predicted m2 = {predicted_m2s[i]:.3f}')
                    
                    plt.figure(figsize=(7, 5))
                    plt.scatter(actual_m2s, predicted_m2s, alpha=0.7, c='b', s=2, label='Test batch')
                    min_val = min(min(actual_m2s), min(predicted_m2s))
                    max_val = max(max(actual_m2s), max(predicted_m2s))
                    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Ideal: y=x')
                    plt.xlabel('$\hat{m}_2$')
                    plt.ylabel('$m_{2,\,θ}$')
                    plt.legend()
                    plt.grid(True)
                    plt.tight_layout()
                    plt.savefig(os.path.join(path_mass, 'masses_m2s_plot.pdf'))
                    plt.close()
                    
                    plt.figure(figsize=(7, 5))
                    plt.scatter(actual_m2s, predicted_m2s-actual_m2s, alpha=0.7, c='b', s=2, label='Test batch')
                    plt.xlabel('$\hat{m}_2$')
                    plt.ylabel('$m_{2,\,θ} - \hat{m}_2$')
                    plt.legend()
                    plt.grid(True)
                    plt.tight_layout()
                    plt.savefig(os.path.join(path_mass, 'masses_absolute_residuals_m2s_plot.pdf'))
                    plt.close()

                    plt.figure(figsize=(7, 5))
                    plt.scatter(actual_m2s, (predicted_m2s-actual_m2s)/actual_etas, alpha=0.7, c='b', s=2, label='Test batch')
                    plt.xlabel('$\hat{m}_2$')
                    plt.ylabel(r'$(m_{2,\,θ} - \hat{m}_2)/\hat{m}_2$')
                    plt.legend()
                    plt.grid(True)
                    plt.tight_layout()
                    plt.savefig(os.path.join(path_mass, 'masses_relative_residuals_m2s_plot.pdf'))
                    plt.close()

                    if not torch.isnan(torch.tensor(train_losses)).any().item():
                        directory=f'loss_plots'
                        path_dir=os.path.join(path, directory)
                        if os.path.isdir(path_dir)==False:
                            os.mkdir(path_dir)
                        
                        plt.plot(range(1,epoch+2),train_losses[0],label='total train')
                        plt.plot(range(1,epoch+2),val_losses[0],label='total val')
                        #plt.xlim(0,1000)
                        plt.yscale('log')
                        plt.legend()
                        plt.grid()
                        plt.tight_layout()
                        plt.savefig(os.path.join(path_dir, 'loss_total.pdf'))
                        plt.close()
                        
                        plt.plot(range(1,epoch+2),train_losses[1],label='df_Newt train')
                        plt.plot(range(1,epoch+2),val_losses[1],label='df_Newt val')
                        #plt.xplim(0,1000)
                        plt.yscale('log')
                        plt.legend()
                        plt.grid()
                        plt.tight_layout()
                        plt.savefig(os.path.join(path_dir, 'loss_df_Newt.pdf'))
                        plt.close()
                        
                        plt.plot(range(1,epoch+2),train_losses[2],label='df_corr train')
                        plt.plot(range(1,epoch+2),val_losses[2],label='df_corr val')
                        #plt.xlim(0,1000)
                        plt.yscale('log')
                        plt.legend()
                        plt.grid()
                        plt.tight_layout()
                        plt.savefig(os.path.join(path_dir, 'loss_df_corr.pdf'))
                        plt.close()
                        
                        plt.plot(range(1,epoch+2),train_losses[3],label='eta_phys train')
                        plt.plot(range(1,epoch+2),val_losses[3],label='eta_phys val')
                        #plt.xlim(0,1000)
                        plt.yscale('log')
                        plt.legend()
                        plt.grid()
                        plt.tight_layout()
                        plt.savefig(os.path.join(path_dir, 'loss_phys_eta.pdf'))
                        plt.close()
                        
                        plt.plot(range(1,epoch+2),train_losses[4],label='Mtot_phys train')
                        plt.plot(range(1,epoch+2),val_losses[4],label='Mtot_phys val')
                        #plt.xlim(0,1000)
                        plt.yscale('log')
                        plt.legend()
                        plt.grid()
                        plt.tight_layout()
                        plt.savefig(os.path.join(path_dir, 'loss_phys_Mtot.pdf'))
                        plt.close()
                        
                        plt.plot(range(1,epoch+2),train_losses[5],label='Mchirp_phys train')
                        plt.plot(range(1,epoch+2),val_losses[5],label='Mchirp_phys val')
                        #plt.xlim(0,1000)
                        plt.yscale('log')
                        plt.legend()
                        plt.grid()
                        plt.tight_layout()
                        plt.savefig(os.path.join(path_dir, 'loss_phys_Mchirp.pdf'))
                        plt.close()
                        
                        plt.plot(range(1,epoch+2),train_losses[6],label='eta_alg train')
                        plt.plot(range(1,epoch+2),val_losses[6],label='eta_alg val')
                        #plt.xlim(0,1000)
                        plt.yscale('log')
                        plt.legend()
                        plt.grid()
                        plt.tight_layout()
                        plt.savefig(os.path.join(path_dir, 'loss_alg_eta.pdf'))
                        plt.close()
                        
                        plt.plot(range(1,epoch+2),train_losses[7],label='Mtot_alg train')
                        plt.plot(range(1,epoch+2),val_losses[7],label='Mtot_alg val')
                        #plt.xlim(0,1000)
                        plt.yscale('log')
                        plt.legend()
                        plt.grid()
                        plt.tight_layout()
                        plt.savefig(os.path.join(path_dir, 'loss_alg_Mtot.pdf'))
                        plt.close()
                        
                        plt.plot(range(1,epoch+2),train_losses[8],label='Mchirp_alg train')
                        plt.plot(range(1,epoch+2),val_losses[8],label='Mchirp_alg val')
                        #plt.xlim(0,1000)
                        plt.yscale('log')
                        plt.legend()
                        plt.grid()
                        plt.tight_layout()
                        plt.savefig(os.path.join(path_dir, 'loss_alg_Mchirp.pdf'))
                        plt.close()
                        
                        plt.plot(range(1,epoch+2),train_losses[9],label='eta train')
                        plt.plot(range(1,epoch+2),val_losses[9],label='eta val')
                        #plt.xlim(0,1000)
                        plt.yscale('log')
                        plt.legend()
                        plt.grid()
                        plt.tight_layout()
                        plt.savefig(os.path.join(path_dir, 'loss_target_eta.pdf'))
                        plt.close()
                        
                        plt.plot(range(1,epoch+2),train_losses[10],label='Mtot train')
                        plt.plot(range(1,epoch+2),val_losses[10],label='Mtot val')
                        #plt.xlim(0,1000)
                        plt.yscale('log')
                        plt.legend()
                        plt.grid()
                        plt.tight_layout()
                        plt.savefig(os.path.join(path_dir, 'loss_target_Mtot.pdf'))
                        plt.close()
                        
                        plt.plot(range(1,epoch+2),train_losses[11],label='Mchirp train')
                        plt.plot(range(1,epoch+2),val_losses[11],label='Mchirp val')
                        #plt.xlim(0,1000)
                        plt.yscale('log')
                        plt.legend()
                        plt.grid()
                        plt.tight_layout()
                        plt.savefig(os.path.join(path_dir, 'loss_target_Mchirp.pdf'))
                        plt.close()
                        
                        #plt.plot(range(1,epoch+2),train_losses[12],label='constrain train')
                        #plt.plot(range(1,epoch+2),val_losses[12],label='constrain val')
                        #plt.xlim(0,1000)
                        #plt.legend()
                        #plt.grid()
                        #plt.tight_layout()
                        #plt.savefig(os.path.join(path_dir, 'loss_constrain.pdf'))
                        #plt.close()
                        
                        
                        plt.plot(range(1,epoch+2),train_losses[0],label='total train')
                        plt.plot(range(1,epoch+2),val_losses[0],label='total val')
                        plt.xlim(0,1000)
                        plt.yscale('log')
                        plt.legend()
                        plt.grid()
                        plt.tight_layout()
                        plt.savefig(os.path.join(path_dir, 'loss_total_zoom.pdf'))
                        plt.close()
                        
                        plt.plot(range(1,epoch+2),train_losses[1],label='df_Newt train')
                        plt.plot(range(1,epoch+2),val_losses[1],label='df_Newt val')
                        plt.xlim(0,1000)
                        plt.yscale('log')
                        plt.legend()
                        plt.grid()
                        plt.tight_layout()
                        plt.savefig(os.path.join(path_dir, 'loss_df_Newt_zoom.pdf'))
                        plt.close()
                        
                        plt.plot(range(1,epoch+2),train_losses[2],label='df_corr train')
                        plt.plot(range(1,epoch+2),val_losses[2],label='df_corr val')
                        plt.xlim(0,1000)
                        plt.yscale('log')
                        plt.legend()
                        plt.grid()
                        plt.tight_layout()
                        plt.savefig(os.path.join(path_dir, 'loss_df_corr_zoom.pdf'))
                        plt.close()
                        
                        plt.plot(range(1,epoch+2),train_losses[3],label='eta_phys train')
                        plt.plot(range(1,epoch+2),val_losses[3],label='eta_phys val')
                        plt.xlim(0,1000)
                        plt.yscale('log')
                        plt.legend()
                        plt.grid()
                        plt.tight_layout()
                        plt.savefig(os.path.join(path_dir, 'loss_phys_eta_zoom.pdf'))
                        plt.close()
                        
                        plt.plot(range(1,epoch+2),train_losses[4],label='Mtot_phys train')
                        plt.plot(range(1,epoch+2),val_losses[4],label='Mtot_phys val')
                        plt.xlim(0,1000)
                        plt.yscale('log')
                        plt.legend()
                        plt.grid()
                        plt.tight_layout()
                        plt.savefig(os.path.join(path_dir, 'loss_phys_Mtot_zoom.pdf'))
                        plt.close()
                        
                        plt.plot(range(1,epoch+2),train_losses[5],label='Mchirp_phys train')
                        plt.plot(range(1,epoch+2),val_losses[5],label='Mchirp_phys val')
                        plt.xlim(0,1000)
                        plt.yscale('log')
                        plt.legend()
                        plt.grid()
                        plt.tight_layout()
                        plt.savefig(os.path.join(path_dir, 'loss_phys_Mchirp_zoom.pdf'))
                        plt.close()
                        
                        plt.plot(range(1,epoch+2),train_losses[6],label='eta_alg train')
                        plt.plot(range(1,epoch+2),val_losses[6],label='eta_alg val')
                        plt.xlim(0,1000)
                        plt.yscale('log')
                        plt.legend()
                        plt.grid()
                        plt.tight_layout()
                        plt.savefig(os.path.join(path_dir, 'loss_alg_eta_zoom.pdf'))
                        plt.close()
                        
                        plt.plot(range(1,epoch+2),train_losses[7],label='Mtot_alg train')
                        plt.plot(range(1,epoch+2),val_losses[7],label='Mtot_alg val')
                        plt.xlim(0,1000)
                        plt.yscale('log')
                        plt.legend()
                        plt.grid()
                        plt.tight_layout()
                        plt.savefig(os.path.join(path_dir, 'loss_alg_Mtot_zoom.pdf'))
                        plt.close()
                        
                        plt.plot(range(1,epoch+2),train_losses[8],label='Mchirp_alg train')
                        plt.plot(range(1,epoch+2),val_losses[8],label='Mchirp_alg val')
                        plt.xlim(0,1000)
                        plt.yscale('log')
                        plt.legend()
                        plt.grid()
                        plt.tight_layout()
                        plt.savefig(os.path.join(path_dir, 'loss_alg_Mchirp_zoom.pdf'))
                        plt.close()
                        
                        plt.plot(range(1,epoch+2),train_losses[9],label='eta train')
                        plt.plot(range(1,epoch+2),val_losses[9],label='eta val')
                        plt.xlim(0,1000)
                        plt.yscale('log')
                        plt.legend()
                        plt.grid()
                        plt.tight_layout()
                        plt.savefig(os.path.join(path_dir, 'loss_target_eta_zoom.pdf'))
                        plt.close()
                        
                        plt.plot(range(1,epoch+2),train_losses[10],label='Mtot train')
                        plt.plot(range(1,epoch+2),val_losses[10],label='Mtot val')
                        plt.xlim(0,1000)
                        plt.yscale('log')
                        plt.legend()
                        plt.grid()
                        plt.tight_layout()
                        plt.savefig(os.path.join(path_dir, 'loss_target_Mtot_zoom.pdf'))
                        plt.close()
                        
                        plt.plot(range(1,epoch+2),train_losses[11],label='Mchirp train')
                        plt.plot(range(1,epoch+2),val_losses[11],label='Mchirp val')
                        plt.xlim(0,1000)
                        plt.yscale('log')
                        plt.legend()
                        plt.grid()
                        plt.tight_layout()
                        plt.savefig(os.path.join(path_dir, 'loss_target_Mchirp_zoom.pdf'))
                        plt.close()
                        
                        #plt.plot(range(1,epoch+2),train_losses[12],label='constrain train')
                        #plt.plot(range(1,epoch+2),val_losses[12],label='constrain val')
                        #plt.xlim(0,1000)
                        #plt.legend()
                        #plt.grid()
                        #plt.tight_layout()
                        #plt.savefig(os.path.join(path_dir, 'loss_constrain_zoom.pdf'))
                        #plt.close()
                    
                path='./'
                directory='models_and_plots'
                path=os.path.join(path, directory)
                if os.path.isdir(path)==False:
                    os.mkdir(path)
                
                directory='multirep_long_exp_denorm'
                path=os.path.join(path, directory)
                if os.path.isdir(path)==False:
                    os.mkdir(path)
        
                directory=f'data{num_datasets}_batch{batch_size}'
                path=os.path.join(path, directory)
                if os.path.isdir(path)==False:
                    os.mkdir(path)
                
                directory=f'repdata{rep_data}_reptrain{rep_train}'
                path=os.path.join(path, directory)
                if os.path.isdir(path)==False:
                    os.mkdir(path)
                
                directory='loss_all'
                path=os.path.join(path, directory)
                if os.path.isdir(path)==False:
                    os.mkdir(path)
                
                '''
                plt.figure(figsize=(10,10))
                for r in range(len(train_losses_global)):
                    plt.plot(range(1,epochs_global[r]+2),train_losses_global[r][0],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title('Train total')
                plt.yscale('log')
                #plt.ylim(bottom=1e-3)
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_train_loss_total.pdf'))
                plt.close()   
                
                plt.figure(figsize=(10,10))
                for r in range(len(train_losses_global)):
                    plt.plot(range(1,epochs_global[r]+2),train_losses_global[r][1],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title(r'Train df$_{Newt}$')
                plt.yscale('log')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_train_loss_df_Newt.pdf'))
                plt.close()   
                
                plt.figure(figsize=(10,10))
                for r in range(len(train_losses_global)):
                    plt.plot(range(1,epochs_global[r]+2),train_losses_global[r][2],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title(r'Train df$_{corr}$')
                plt.yscale('log')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_train_loss_df_corr.pdf'))
                plt.close()   
                
                plt.figure(figsize=(10,10))
                for r in range(len(train_losses_global)):
                    plt.plot(range(1,epochs_global[r]+2),train_losses_global[r][3],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title('Train phys eta')
                plt.yscale('log')
                #plt.ylim(bottom=1e-7)
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_train_loss_phys_eta.pdf'))
                plt.close()   
                
                plt.figure(figsize=(10,10))
                for r in range(len(train_losses_global)):
                    plt.plot(range(1,epochs_global[r]+2),train_losses_global[r][4],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title('Train phys Mtot')
                plt.yscale('log')
                #plt.ylim(bottom=1e-3)
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_train_loss_phys_Mtot.pdf'))
                plt.close()   
                
                plt.figure(figsize=(10,10))
                for r in range(len(train_losses_global)):
                    plt.plot(range(1,epochs_global[r]+2),train_losses_global[r][5],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title('Train phys Mchirp')
                plt.yscale('log')
                #plt.ylim(bottom=1e-4)
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_train_loss_phys_Mchirp.pdf'))
                plt.close()   
                
                plt.figure(figsize=(10,10))
                for r in range(len(train_losses_global)):
                    plt.plot(range(1,epochs_global[r]+2),train_losses_global[r][6],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title('Train alg eta')
                plt.yscale('log')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_train_loss_alg_eta.pdf'))
                plt.close()   
                
                plt.figure(figsize=(10,10))
                for r in range(len(train_losses_global)):
                    plt.plot(range(1,epochs_global[r]+2),train_losses_global[r][7],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title('Train alg Mtot')
                plt.yscale('log')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_train_loss_alg_Mtot.pdf'))
                plt.close()   
                
                plt.figure(figsize=(10,10))
                for r in range(len(train_losses_global)):
                    plt.plot(range(1,epochs_global[r]+2),train_losses_global[r][8],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title('Train alg Mchirp')
                plt.yscale('log')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_train_loss_alg_Mchirp.pdf'))
                plt.close()   
                
                plt.figure(figsize=(10,10))
                for r in range(len(train_losses_global)):
                    plt.plot(range(1,epochs_global[r]+2),train_losses_global[r][9],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title('Train target eta')
                plt.yscale('log')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_train_loss_target_eta.pdf'))
                plt.close()   
                
                plt.figure(figsize=(10,10))
                for r in range(len(train_losses_global)):
                    plt.plot(range(1,epochs_global[r]+2),train_losses_global[r][10],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title('Train target Mtot')
                plt.yscale('log')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_train_loss_target_Mtot.pdf'))
                plt.close()   
                
                plt.figure(figsize=(10,10))
                for r in range(len(train_losses_global)):
                    plt.plot(range(1,epochs_global[r]+2),train_losses_global[r][11],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title('Train target Mchirp')
                plt.yscale('log')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_train_loss_target_Mchirp.pdf'))
                plt.close()   
                
                plt.figure(figsize=(10,10))
                for r in range(len(train_losses_global)):
                     plt.plot(range(1,epochs_global[r]+2),train_losses_global[r][12],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title('Train constrain')
                plt.yscale('log')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_train_loss_constraint.pdf'))
                plt.close()   
                
                plt.figure(figsize=(10,10))
                for r in range(len(val_losses_global)):
                    plt.plot(range(1,epochs_global[r]+2),val_losses_global[r][0],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title('Validation total')
                plt.yscale('log')
                #plt.ylim(bottom=1e-2)
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_val_loss_total.pdf'))
                plt.close()   
                
                plt.figure(figsize=(10,10))
                for r in range(len(val_losses_global)):
                    plt.plot(range(1,epochs_global[r]+2),val_losses_global[r][1],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title(r'Validation df$_{Newt}$')
                plt.yscale('log')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_val_loss_df_Newt.pdf'))
                plt.close()   
                
                plt.figure(figsize=(10,10))
                for r in range(len(val_losses_global)):
                    plt.plot(range(1,epochs_global[r]+2),val_losses_global[r][2],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title(r'Validation df$_{corr}$')
                plt.yscale('log')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_val_loss_df_corr.pdf'))
                plt.close()   
                
                plt.figure(figsize=(10,10))
                for r in range(len(val_losses_global)):
                    plt.plot(range(1,epochs_global[r]+2),val_losses_global[r][3],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title('Validation phys eta')
                plt.yscale('log')
                #plt.ylim(bottom=1e-7)
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_val_loss_phys_eta.pdf'))
                plt.close()   
                
                plt.figure(figsize=(10,10))
                for r in range(len(val_losses_global)):
                    plt.plot(range(1,epochs_global[r]+2),val_losses_global[r][4],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title('Validation phys Mtot')
                plt.yscale('log')
                #plt.ylim(bottom=1e-3)
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_val_loss_phys_Mtot.pdf'))
                plt.close()   
                
                plt.figure(figsize=(10,10))
                for r in range(len(val_losses_global)):
                    plt.plot(range(1,epochs_global[r]+2),val_losses_global[r][5],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title('Validation phys Mchirp')
                plt.yscale('log')
                #plt.ylim(bottom=1e-4)
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_val_loss_phys_Mchirp.pdf'))
                plt.close()   
                
                plt.figure(figsize=(10,10))
                for r in range(len(val_losses_global)):
                    plt.plot(range(1,epochs_global[r]+2),val_losses_global[r][6],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title('Validation alg eta')
                plt.yscale('log')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_val_loss_alg_eta.pdf'))
                plt.close()   
                
                plt.figure(figsize=(10,10))
                for r in range(len(val_losses_global)):
                    plt.plot(range(1,epochs_global[r]+2),val_losses_global[r][7],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title('Validation alg Mtot')
                plt.yscale('log')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_val_loss_alg_Mtot.pdf'))
                plt.close()   
                
                plt.figure(figsize=(10,10))
                for r in range(len(val_losses_global)):
                    plt.plot(range(1,epochs_global[r]+2),val_losses_global[r][8],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title('Validation alg Mchirp')
                plt.yscale('log')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_val_loss_alg_Mchirp.pdf'))
                plt.close()   
                
                plt.figure(figsize=(10,10))
                for r in range(len(val_losses_global)):
                    plt.plot(range(1,epochs_global[r]+2),val_losses_global[r][9],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title('Validation target eta')
                plt.yscale('log')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_val_loss_target_eta.pdf'))
                plt.close()   
                
                plt.figure(figsize=(10,10))
                for r in range(len(val_losses_global)):
                    plt.plot(range(1,epochs_global[r]+2),val_losses_global[r][10],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title('Validation target Mtot')
                plt.yscale('log')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_val_loss_target_Mtot.pdf'))
                plt.close()   
                
                plt.figure(figsize=(10,10))
                for r in range(len(val_losses_global)):
                    plt.plot(range(1,epochs_global[r]+2),val_losses_global[r][11],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title('Validation target Mchirp')
                plt.yscale('log')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_val_loss_target_Mchirp.pdf'))
                plt.close()   
                
                plt.figure(figsize=(10,10))
                for r in range(len(val_losses_global)):
                     plt.plot(range(1,epochs_global[r]+2),val_losses_global[r][12],label=f'Run {r+1}')
                plt.legend(loc='best',bbox_to_anchor=(1., 0., 0., 1.))
                plt.title('Validation constrain')
                plt.yscale('log')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.grid()
                plt.tight_layout()
                plt.savefig(os.path.join(path, 'global_val_loss_constraint.pdf'))
                plt.close()
                '''
                final_results = {
                    'factor_targ': np.array(factors).T[0],
                    'factor_df': np.array(factors).T[1],
                    'factor_phys': np.array(factors).T[2],
                    'factor_alg': np.array(factors).T[3],
                    'Mchirp': Mchirp_losses_means,
                    'Mtot': Mtot_losses_means,
                    'eta': eta_losses_means,
                    'sum': sum_losses_means,
                    'final_train_loss': final_train_losses,
                    'final_val_loss': final_val_losses,
                    'm1': m1_losses_means,
                    'm2': m2_losses_means,
                    'epochs': total_epochs,
                    'time': total_time,
                    'lr': final_lr
                }
            
                path='./'
                directory='models_and_plots'
                path=os.path.join(path, directory)
                if os.path.isdir(path)==False:
                    os.mkdir(path)
                
                directory='multirep_long_exp_denorm'
                path=os.path.join(path, directory)
                if os.path.isdir(path)==False:
                    os.mkdir(path)
        
                directory=f'data{num_datasets}_batch{batch_size}'
                path=os.path.join(path, directory)
                if os.path.isdir(path)==False:
                    os.mkdir(path)
                
                directory=f'repdata{rep_data}_reptrain{rep_train}'
                path=os.path.join(path, directory)
                if os.path.isdir(path)==False:
                    os.mkdir(path)
                
                df_final_results=pd.DataFrame(final_results)
                df_final_results.index += 1
                df_final_results.to_csv(os.path.join(path,'accuracy.csv'), index=False)
                df_final_results

                with open(f"./models_and_plots/multirep_long_exp_denorm/data{num_datasets}_batch{batch_size}/repdata{rep_data}_reptrain{rep_train}/train_losses_global.json", "w") as f:
                    json.dump(train_losses_global, f)
                with open(f"./models_and_plots/multirep_long_exp_denorm/data{num_datasets}_batch{batch_size}/repdata{rep_data}_reptrain{rep_train}/val_losses_global.json", "w") as f:
                    json.dump(val_losses_global, f)
                with open(f"./models_and_plots/multirep_long_exp_denorm/data{num_datasets}_batch{batch_size}/repdata{rep_data}_reptrain{rep_train}/epochs_global.json", "w") as f:
                    json.dump(epochs_global, f)
()