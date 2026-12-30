# Modified for RV2SQ comparison. See adapters/extract_roblue.py for the exact changes.
# ha7ilm/roblue 9dd1dcb, GPL-3.0, upstream/roblue/LICENSE
# deepSI 3e56f12, BSD-3-Clause, upstream/deepsi/LICENSE
# Copyright (c) 2019-2020, Gerben Beintema. All rights reserved.
import torch
from torch import nn, optim
import numpy as np


class feed_forward_nn(nn.Module): #a simple MLP
    def __init__(self,n_in=6, n_out=5, n_nodes_per_layer=64, n_hidden_layers=2, activation=nn.Tanh):
        super(feed_forward_nn,self).__init__()
        self.n_in = n_in
        self.n_out = n_out
        seq = [nn.Linear(n_in,n_nodes_per_layer),activation()]
        assert n_hidden_layers>0
        for i in range(n_hidden_layers-1):
            seq.append(nn.Linear(n_nodes_per_layer,n_nodes_per_layer))
            seq.append(activation())
        seq.append(nn.Linear(n_nodes_per_layer,n_out))
        self.net = nn.Sequential(*seq)
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.constant_(m.bias, val=0) #bias
    def forward(self,X):
        return self.net(X)  


class simple_res_net(nn.Module):
    def __init__(self, n_in=6, n_out=5, n_nodes_per_layer=64, n_hidden_layers=2, activation=nn.Tanh):
        #linear + non-linear part 
        super(simple_res_net,self).__init__()
        self.net_lin = nn.Linear(n_in,n_out)
        self.n_in = n_in
        self.n_out = n_out
        if n_hidden_layers>0:
            self.net_non_lin = feed_forward_nn(n_in,n_out,n_nodes_per_layer=n_nodes_per_layer,n_hidden_layers=n_hidden_layers,activation=activation)
        else:
            self.net_non_lin = None

    def forward(self,x):
        if self.net_non_lin is not None:
            return self.net_lin(x) + self.net_non_lin(x)
        else: #linear
            return self.net_lin(x)

from_exp_dir=True
exp_model_counter=6
exp_nn_size=205
very_debug=False
tgt_device="cpu"
filter_from=200
def diff_fd(x, u=None, dim=0, dt=0.004): 
    assert dim==0, "Only dim=0 is supported for now"
    if u is None: u = torch.zeros_like(x)
    F_x = torch.fft.rfft(x, dim=dim)
    F_u = torch.fft.rfft(u, dim=dim)

    w = ((((torch.arange(0,(x.shape[dim]//2+1)))/x.shape[dim])*(2*torch.pi))) #TODO to make it general
    j = torch.tensor(complex(0,1))
    F_d_x = (w*j)[None,:].T*F_x
    F_dd_x = (-w*w)[None,:].T*F_x
    
    F_x[filter_from:,:] = 0
    F_d_x[filter_from:,:] = 0
    F_dd_x[filter_from:,:] = 0
    F_u[filter_from:,:] = 0
    x = torch.fft.irfft(F_x,dim=dim)
    d_x = torch.fft.irfft(F_d_x,dim=dim)*(1/dt)
    dd_x = torch.fft.irfft(F_dd_x,dim=dim)*(1/dt)**2
    u = torch.fft.irfft(F_u,dim=dim)
    return (x, d_x, dd_x, u)

class F_robust_nn(nn.Module):
    """
    This is the combined model, i.e. f_rhs(x,v,tau)=[v f_fwd(x,v,tau)]. 
    """
    def __init__(self, nx, nu, params, normalization):
        super(F_robust_nn, self).__init__()
        assert nx == 12
        assert nu == 6
        self.robot = params
        self.CONF_SERIAL_ACC = 0
        self.CONF_PARALLEL_1SAMP = 1
        self.CONF_SERIAL_ACC_ALLIN = 2
        self.CONF_SERIAL_ACC_ALLIN_NOFRIC = 3
        self.CONF_FRICNN_V = 4
        self.CONF_FRICNN_V_P = 5
        self.CONF_FRICNN_ANN = 7
        self.CONF_FRICNN_ANN2 = 8

        #NN settings
        if not from_exp_dir: self.nn_configuration = self.CONF_FRICNN_V_P #else based on exp_model_counter
        else:
            if exp_model_counter in [4,5]: 
                self.nn_configuration = self.CONF_SERIAL_ACC 
            elif exp_model_counter in [8,9]: 
                self.nn_configuration = self.CONF_SERIAL_ACC_ALLIN 
            elif exp_model_counter in [10,11]:
                self.nn_configuration = self.CONF_SERIAL_ACC_ALLIN_NOFRIC
            elif exp_model_counter == 12:
                self.nn_configuration = self.CONF_FRICNN_V
            elif exp_model_counter == 13:
                self.nn_configuration = self.CONF_FRICNN_V_P
            elif exp_model_counter == 14:
                self.nn_configuration = self.CONF_FRICNN_ANN
            elif exp_model_counter == 15:
                self.nn_configuration = self.CONF_FRICNN_ANN2
            else: 
                self.nn_configuration = self.CONF_PARALLEL_1SAMP 
        self.robustify_nn = True if not from_exp_dir else not exp_model_counter==3  #TUNEIT #IMPORTANT

        self.disable_Minv = False if not from_exp_dir else exp_model_counter in [9,11]
        if self.nn_configuration == self.CONF_SERIAL_ACC:
            N_net_in = 24 #acc
        elif self.nn_configuration == self.CONF_PARALLEL_1SAMP:
            N_net_in = 18 #pos, vel, tau
        elif self.nn_configuration == self.CONF_SERIAL_ACC_ALLIN:
            N_net_in = 33+18 if not self.disable_Minv else 28+18 
        elif self.nn_configuration == self.CONF_SERIAL_ACC_ALLIN_NOFRIC:
            N_net_in = 33 if not self.disable_Minv else 28
        elif self.nn_configuration == self.CONF_FRICNN_V:
            N_net_in = 1
        elif self.nn_configuration == self.CONF_FRICNN_V_P:
            N_net_in = 7
        elif self.nn_configuration == self.CONF_FRICNN_ANN:
            N_net_in = 1
            N_net_in_2 = 18
        elif self.nn_configuration == self.CONF_FRICNN_ANN2:
            N_net_in = 1
            N_net_in_2 = 18
        else: #this is needed because of torchscript
            N_net_in = 0
        N_nodes_per_layer = 100 if not from_exp_dir else exp_nn_size
        if self.nn_configuration in [self.CONF_FRICNN_V, self.CONF_FRICNN_V_P, self.CONF_FRICNN_ANN, self.CONF_FRICNN_ANN2]:
            N_net_out = 1
            self.friction_nns = []
            for i in range(6):
                self.friction_nns.append(simple_res_net(n_in=N_net_in, n_out=N_net_out, n_nodes_per_layer=N_nodes_per_layer, n_hidden_layers=1, activation=nn.ReLU))
                setattr(self,'friction_nn_'+str(i),self.friction_nns[-1]) #add to the object so that torch / deepSI can discover it to optimize
            if self.nn_configuration in [self.CONF_FRICNN_ANN, self.CONF_FRICNN_ANN2]:
                N_net_out_2 = 6
                self.nn = simple_res_net(n_in=N_net_in_2, n_out=N_net_out_2, n_nodes_per_layer=N_nodes_per_layer, n_hidden_layers=1, activation=nn.ReLU)
        else:
            N_net_out = 6
            self.nn = simple_res_net(n_in=N_net_in, n_out=N_net_out, n_nodes_per_layer=N_nodes_per_layer, n_hidden_layers=1, activation=nn.ReLU)

        self.u_std = normalization['u_std'].to(tgt_device) if normalization is not None else torch.ones(6).to(tgt_device)
        self.u_mean = normalization['u_mean'].to(tgt_device) if normalization is not None else torch.zeros(6).to(tgt_device)
        self.pos_std = normalization['pos_std'].to(tgt_device) if normalization is not None else torch.ones(6).to(tgt_device)
        self.pos_mean = normalization['pos_mean'].to(tgt_device) if normalization is not None else torch.zeros(6).to(tgt_device)
        self.v_std = normalization['v_std'].to(tgt_device) if normalization is not None else torch.ones(6).to(tgt_device)
        self.v_mean = normalization['v_mean'].to(tgt_device) if normalization is not None else torch.zeros(6).to(tgt_device)
        self.a_std = normalization['a_std'].to(tgt_device) if normalization is not None else torch.ones(6).to(tgt_device)
        self.a_mean = normalization['a_mean'].to(tgt_device) if normalization is not None else torch.zeros(6).to(tgt_device)
        self.robot_out_std = self.a_std
        self.robot_out_mean = self.a_mean
        self.res_std = self.a_std #for only_ann
        self.res_mean = self.a_mean
        self.ann_influence = 1.0
        self.robot_influence = 1.0
        self.only_ann = False if not from_exp_dir else exp_model_counter==0 #PAPER
        self.disable_nn = False
        self.auto_decorrelation = False
        self.decorrelation_matrix = torch.empty(6,6).to(tgt_device)
        self.decorrelation_matrix_set = False
        self.inside_loss = False
        self.pvu_mean_set = False
        self.Minv_mean_set = False
        self.Minv_G_std = self.a_std
        self.Minv_G_mean = self.a_mean
        self.Minv_tau_hyd_std = self.a_std
        self.Minv_tau_hyd_mean = self.a_mean
        self.Minv_C_v_std = self.a_std
        self.Minv_C_v_mean = self.a_mean
        self.Minv_f_vis_std = self.a_std
        self.Minv_f_vis_mean = self.a_mean
        self.Minv_f_coul_v_std = self.a_std
        self.Minv_f_coul_v_mean = self.a_mean
        self.Minv_f_coul_2_v_std = self.a_std
        self.Minv_f_coul_2_v_mean = self.a_mean
        self.Minv_tau_m_u_std = self.a_std
        self.Minv_tau_m_u_mean = self.a_mean
        self.friction_mean = self.u_mean
        self.friction_std = self.u_std

    @staticmethod
    def get_decorrelation_matrix(X):
        C = torch.cov(X.T)
        L = torch.linalg.cholesky(C,upper=False)
        A = torch.linalg.inv(L)
        return A

    def forward(self, x, u):   
        if self.only_ann:
            robot_out = torch.zeros_like(x)
            robot_out[:,0:6] = x[:,6:12]
        else:
            if self.nn_configuration in [self.CONF_SERIAL_ACC_ALLIN, self.CONF_SERIAL_ACC_ALLIN_NOFRIC, self.CONF_FRICNN_V, self.CONF_FRICNN_V_P, self.CONF_FRICNN_ANN, self.CONF_FRICNN_ANN2]:
                self.robot.enable_parts_dict = True
            robot_out = self.robot(x,u)
        if self.robustify_nn and not self.disable_nn:
            if not self.pvu_mean_set and self.inside_loss:
                with torch.no_grad():
                    self.u_std = torch.std(u.reshape((-1,6)),dim=0)
                    """
                    #plot x with plotly on 6 subplots:
                    import plotly.graph_objects as go
                    fig = go.Figure()
                    for i in range(12):
                        fig.add_trace(go.Scatter(y=x[:,i].cpu().detach().numpy()))
                    fig.show()
                    """
                    self.u_mean = torch.mean(u.reshape((-1,6)),dim=0)
                    self.pos_std = torch.std(x.reshape((-1,12))[:,0:6],dim=0)
                    self.pos_mean = torch.mean(x.reshape((-1,12))[:,0:6],dim=0)
                    self.v_std = torch.std(x.reshape((-1,12))[:,6:12],dim=0)
                    self.v_mean = torch.mean(x.reshape((-1,12))[:,6:12],dim=0)
                    if self.robot.enable_parts_dict:
                        self.robot_out_mean = torch.mean(robot_out['x_dot_result'][:,6:12].reshape((-1,6)),dim=0)
                        self.robot_out_std = torch.std(robot_out['x_dot_result'][:,6:12].reshape((-1,6)),dim=0)
                    else:
                        self.robot_out_mean = torch.mean(robot_out[:,6:12].reshape((-1,6)),dim=0)
                        self.robot_out_std = torch.std(robot_out[:,6:12].reshape((-1,6)),dim=0)
                    self.pvu_mean_set = True
            #we get cmults through 1/std, and offsets through mean
            if self.nn_configuration == self.CONF_SERIAL_ACC:
                net_in = torch.concat( [ ((x[:,6:12]-self.v_mean)/self.v_std), ((x[:,0:6]-self.pos_mean)/self.pos_std), (u-self.u_mean)/self.u_std, (robot_out[:,6:12]-self.robot_out_mean)/self.robot_out_std], dim=1)
                net_out = self.nn(net_in)
            elif self.nn_configuration == self.CONF_PARALLEL_1SAMP:
                net_in = torch.concat( [ ((x[:,6:12]-self.v_mean)/self.v_std), ((x[:,0:6]-self.pos_mean)/self.pos_std), (u-self.u_mean)/self.u_std] , dim=1)
                #if x.shape[0] != 501: breakpoint() #break on loss
                #cov1 = net_in.T@net_in  # net_in.var(dim=0)
                if self.auto_decorrelation:
                    if not self.decorrelation_matrix_set and self.inside_loss:
                        #if x.shape[0] != 501: breakpoint() #break on loss
                        with torch.no_grad():
                            self.decorrelation_matrix = F_robust_nn.get_decorrelation_matrix(net_in).detach()
                            self.decorrelation_matrix_set = True
                    if self.decorrelation_matrix_set:
                        net_in = net_in @ self.decorrelation_matrix.T
                        #cov2 = net_in.T@net_in
                net_out = self.nn(net_in)
            elif self.nn_configuration == self.CONF_SERIAL_ACC_ALLIN or self.nn_configuration == self.CONF_SERIAL_ACC_ALLIN_NOFRIC:
                def M_inverse_at(x):
                    if type(x)==int: return torch.tensor(x)
                    if self.disable_Minv: return x
                    return torch.reshape((torch.stack((x,),dim=1)@robot_out['M_inverse']),(-1,6))
                def matmul2(C,qd_rad):
                    return torch.matmul(C, qd_rad[:,:,None])[:,:,0]
                Minv_G = M_inverse_at(robot_out['G'])
                Minv_tau_hyd = M_inverse_at(robot_out['G_hyd']-robot_out['G'])
                Minv_C_v = M_inverse_at(matmul2(robot_out['C'],robot_out['qd_rad']))
                Minv_f_vis = M_inverse_at(robot_out['f_vis_v'])
                Minv_f_coul_v = M_inverse_at(robot_out['f_coul_v'])
                Minv_f_coul_2_v = M_inverse_at(robot_out['f_coul_2_v'])
                Minv_tau_m_u = M_inverse_at(robot_out['tau_m_u'])
                if not self.Minv_mean_set and self.inside_loss:
                    with torch.no_grad():
                        self.Minv_G_std = torch.std(Minv_G.reshape((-1,6)),dim=0)
                        self.Minv_G_std[5] = 1. #remove any 0 elements from std
                        self.Minv_G_mean = torch.mean(Minv_G.reshape((-1,6)),dim=0)
                        self.Minv_tau_hyd_std = torch.std(Minv_tau_hyd.reshape((-1,6)),dim=0)
                        if self.disable_Minv: self.Minv_tau_hyd_std[[0,2,3,4,5]]=1.
                        else: self.Minv_tau_hyd_std[5] = 1.0 #remove any 0 elements from std
                        self.Minv_tau_hyd_mean = torch.mean(Minv_tau_hyd.reshape((-1,6)),dim=0)
                        self.Minv_C_v_std = torch.std(Minv_C_v.reshape((-1,6)),dim=0)
                        self.Minv_C_v_mean = torch.mean(Minv_C_v.reshape((-1,6)),dim=0)
                        if self.nn_configuration != self.CONF_SERIAL_ACC_ALLIN_NOFRIC:
                            self.Minv_f_vis_std = torch.std(Minv_f_vis.reshape((-1,6)),dim=0)
                            self.Minv_f_vis_mean = torch.mean(Minv_f_vis.reshape((-1,6)),dim=0)
                            self.Minv_f_coul_v_std = torch.std(Minv_f_coul_v.reshape((-1,6)),dim=0)
                            self.Minv_f_coul_v_mean = torch.mean(Minv_f_coul_v.reshape((-1,6)),dim=0)
                            self.Minv_f_coul_2_v_std = torch.std(Minv_f_coul_2_v.reshape((-1,6)),dim=0)
                            self.Minv_f_coul_2_v_mean = torch.mean(Minv_f_coul_2_v.reshape((-1,6)),dim=0)
                        self.Minv_tau_m_u_std = torch.std(Minv_tau_m_u.reshape((-1,6)),dim=0)
                        self.Minv_tau_m_u_mean = torch.mean(Minv_tau_m_u.reshape((-1,6)),dim=0)
                        self.Minv_mean_set = True
                tau_hyd_concat_full = (Minv_tau_hyd-self.Minv_tau_hyd_mean)/self.Minv_tau_hyd_std
                Minv_G_concat_full = ((Minv_G-self.Minv_G_mean)/self.Minv_G_std)
                if self.disable_Minv: 
                    tau_hyd_concat_reduced = tau_hyd_concat_full[:,[1,]]
                    Minv_G_concat_reduced = Minv_G_concat_full[:,[1,2,3,4]]
                else: 
                    tau_hyd_concat_reduced = tau_hyd_concat_full[:,0:5]
                    Minv_G_concat_reduced = Minv_G_concat_full[:,[0,1,2,3,4]]
                to_concat = [ ((x[:,6:12]-self.v_mean)/self.v_std), #0  +6
                    ((x[:,0:6]-self.pos_mean)/self.pos_std), #6  +6
                    (Minv_tau_m_u-self.Minv_tau_m_u_mean)/self.Minv_tau_m_u_std, #12  +6
                    ((Minv_C_v-self.Minv_C_v_mean)/self.Minv_C_v_std)[:,0:5], #18  +5
                    Minv_G_concat_reduced, #23  +5|4d
                    tau_hyd_concat_reduced, ] #28|27d  +5|1d     --> (end) 33 | 28d
                if self.nn_configuration == self.CONF_SERIAL_ACC_ALLIN:
                    #we don't add the friction terms in case of CONF_SERIAL_ACC_ALLIN_NOFRIC
                    to_concat.append((Minv_f_vis-self.Minv_f_vis_mean)/self.Minv_f_vis_std) 
                    to_concat.append((Minv_f_coul_v-self.Minv_f_coul_v_mean)/self.Minv_f_coul_v_std) 
                    to_concat.append((Minv_f_coul_2_v-self.Minv_f_coul_2_v_mean)/self.Minv_f_coul_2_v_std) 
                net_in = torch.concat(to_concat, dim=1)
                assert net_in.isnan().sum() == 0, "net_in has nan"
                net_out = self.nn(net_in)
                if very_debug:
                    #plot all the items in net_in (data is in 0th dimension, 1st dimension is the channels).
                    #plot each of the channels on subplots. 
                    fig = make_subplots(rows=net_in.shape[1], cols=1, shared_xaxes=True)
                    for i in range(net_in.shape[1]):
                        fig.add_trace(go.Scatter(y=net_in[:,i].detach(), name=f'net_in {i}'), row=i+1, col=1)
                    fig.update_layout(height=10000, width=1000, title_text="net_in")
                    fig.write_html('net_in.html')
                    #fig.show()
                    print
            elif self.nn_configuration in [self.CONF_FRICNN_V, self.CONF_FRICNN_V_P, self.CONF_FRICNN_ANN, self.CONF_FRICNN_ANN2]:
                if not self.Minv_mean_set and self.inside_loss:
                    with torch.no_grad():
                        ret_diff_fd = diff_fd(x[:,0:6], None, dim=0, dt=data_dt)
                        a_from_data = ret_diff_fd[2]
                        tau_f = -torch.matmul(robot_out['M'], a_from_data[:,:,None])[:,:,0]-robot_out['G_hyd']-torch.matmul(robot_out['C'], x[:,6:12][:,:,None])[:,:,0]+robot_out['tau_m_u'] #Double check parallelization with for loop 
                        #parallelization check:
                        #tau_f_b_collect = []
                        #for i in range(45000):
                        #    tau_f_b_collect.append(-torch.matmul(robot_out['M'][(i,),:,:], a_from_data[(i,),:,None])[:,:,0]-robot_out['G_hyd'][(i,),:]-torch.matmul(robot_out['C'][(i,),:,:], x[(i,),6:12][:,:,None])[:,:,0]+robot_out['tau_m_u'][(i,),:])
                        #torch.set_printoptions(precision=10)
                        #print((torch.cat(tau_f_b_collect, dim=0)-tau_f).abs().sum())
                        self.tau_f_std = tau_f.std(dim=0)
                        self.tau_f_mean = tau_f.mean(dim=0)
                        self.Minv_mean_set = True
                if self.nn_configuration == self.CONF_FRICNN_V:
                    #the net input should be only the velocities:
                    net_in = (x[:,6:12]-self.v_mean)/self.v_std
                    net_outs = []
                    for i in range(6):
                        net_outs.append(self.friction_nns[i](net_in[:,(i,)]))
                    net_out = torch.stack(net_outs, dim=1)[:,:,0]
                elif self.nn_configuration == self.CONF_FRICNN_V_P:
                    #the net input should be only the velocities:
                    net_in_v = (x[:,6:12]-self.v_mean)/self.v_std
                    net_in_p = (x[:,0:6]-self.pos_mean)/self.pos_std
                    net_outs = []
                    for i in range(6):
                        net_in = torch.cat((net_in_v[:,(i,)], net_in_p), dim=1)
                        net_outs.append(self.friction_nns[i](net_in))
                    net_out = torch.stack(net_outs, dim=1)[:,:,0]
                elif self.nn_configuration == self.CONF_FRICNN_ANN or self.nn_configuration == self.CONF_FRICNN_ANN2:
                    #the net input should be only the velocities:
                    net_in = (x[:,6:12]-self.v_mean)/self.v_std
                    net_outs = []
                    for i in range(6):
                        net_outs.append(self.friction_nns[i](net_in[:,(i,)]))
                    net_out = torch.stack(net_outs, dim=1)[:,:,0]
                    net_in_2 = torch.concat( [ ((x[:,6:12]-self.v_mean)/self.v_std), ((x[:,0:6]-self.pos_mean)/self.pos_std), (u-self.u_mean)/self.u_std] , dim=1)
                    net_out_2 = self.nn(net_in_2)
            else: #this is needed because of torchscript
                net_in = torch.zeros_like(robot_out[:,6:12])
                net_out = net_in
            if very_debug:
                print('net_in std:', net_in.std(dim=0))
                print('net_in mean:', net_in.mean(dim=0))
                print('net_out std:', net_out.std(dim=0))
                print('net_out mean:', net_out.mean(dim=0))
                if net_in.std(dim=0).max()>1.5 or net_in.std(dim=0).min()<0.5:
                    print('VERY_WARNING: net_in.std out of limits')
            if self.nn_configuration == self.CONF_PARALLEL_1SAMP:
                module_out = torch.cat((robot_out[:,0:6], self.robot_influence*robot_out[:,6:12] + self.ann_influence*(net_out*self.res_std+self.res_mean)), dim=1)
            elif self.nn_configuration == self.CONF_SERIAL_ACC:
                module_out = torch.cat((robot_out[:,0:6], net_out*self.a_std+self.a_mean), dim=1)
            elif self.nn_configuration == self.CONF_SERIAL_ACC_ALLIN or self.nn_configuration == self.CONF_SERIAL_ACC_ALLIN_NOFRIC:
                module_out = torch.cat((robot_out['x_dot_result'][:,0:6], net_out*self.a_std+self.a_mean), dim=1)
            elif self.nn_configuration == self.CONF_FRICNN_V or self.nn_configuration == self.CONF_FRICNN_V_P:
                def M_inverse_at(x):
                    return torch.reshape((torch.stack((x,),dim=1)@robot_out['M_inverse']),(-1,6))
                #net_out = torch.randn_like(net_out)
                robot_additional_part = (M_inverse_at(net_out*self.tau_f_std+self.tau_f_mean))
                #robot_additional_part_collect = []
                #for i in range(45000):
                #    robot_additional_part_collect.append(    torch.reshape((torch.stack((    (net_out[(i,),:]*self.tau_f_std+self.tau_f_mean)    ,),dim=1)@robot_out['M_inverse'][(i,),:,:]),(-1,6))   )
                #robot_additional_part_collect = torch.stack(robot_additional_part_collect, dim=0)[:,0,:]
                #torch.set_printoptions(precision=10)
                #print((robot_additional_part_collect - robot_additional_part).abs().sum())

                module_out = torch.cat( (robot_out['x_dot_result'][:,0:6], robot_out['x_dot_result'][:,6:12] + robot_additional_part), dim=1 )
            elif self.nn_configuration == self.CONF_FRICNN_ANN:
                def M_inverse_at(x):
                    return torch.reshape((torch.stack((x,),dim=1)@robot_out['M_inverse']),(-1,6))
                alpha_v_part = 0.5
                alpha_remains = 0.5
                robot_additional_part = (M_inverse_at((alpha_v_part*net_out+alpha_remains*net_out_2)*self.tau_f_std+self.tau_f_mean))
                module_out = torch.cat( (robot_out['x_dot_result'][:,0:6], robot_out['x_dot_result'][:,6:12] + robot_additional_part), dim=1 )
            elif self.nn_configuration == self.CONF_FRICNN_ANN2:
                def M_inverse_at(x):
                    return torch.reshape((torch.stack((x,),dim=1)@robot_out['M_inverse']),(-1,6))
                robot_additional_part = (M_inverse_at(net_out*self.tau_f_std+self.tau_f_mean)) + (self.res_std*net_out_2+self.res_mean)
                module_out = torch.cat( (robot_out['x_dot_result'][:,0:6], robot_out['x_dot_result'][:,6:12] + robot_additional_part), dim=1 )
            #we_have_nans = torch.any(net_out[:,i].std().isnan()) or torch.any(net_out[:,i].std().isnan())
            #print('NaNs:',we_have_nans)
            #print('net_in covariance:', net_in.T@net_in)
            #print('net_in mean|std:',float(net_in.mean()),float(net_in.std()), ' and channel wise:',[(float(net_in[:,i].mean()),float(net_in[:,i].std())) for i in range(net_in.shape[1])])
            #print('net_in covariance:', net_in.T@net_in)
            #print('net_out mean|std:' ,float(net_out.mean()),float(net_out.std()),' and channel wise:',[(float(net_out[:,i].mean()),float(net_out[:,i].std())) for i in range(net_out.shape[1])])
        else:
            module_out = robot_out if not self.robot.enable_parts_dict else robot_out['x_dot_result']
        return module_out


