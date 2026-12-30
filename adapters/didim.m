% RV2SQ recordings -> unmodified BIRDy DIDIM_identification.
args=argv(); load(args{1}); source('adapters/robot.m');
if exist('.deps/mex/Inertia_M_Beta_RV2SQ.mex','file'),addpath('.deps/mex','-begin');end
b=struct('codeImplementation','classic','integrationAlgorithm','rk1', ...
  'experimentOnTrueRobot',false,'interpolationAlgorithm','previous', ...
  'interpolationAlgorithmExp','previous','samplingBorder',50,'decimRate',4, ...
  't_i',t(1),'t_f',t(end),'nbSamples',numel(t),'nbCtrlSamples',columns(qref),'dt',t(2)-t(1));
b.trajectoryData.getTrajectoryData=@(varargin) [ddqref;dqref;qref];
% The common filter also requests noiseless channels for ML diagnostics. DIDIM
% reads only its seventh output, Taum after trimming and decimation.
obs=struct('Taum',tau,'Qm',qm,'Q',NaN(size(qm)),'Tau',NaN(size(tau)));
ex.getExperimentData=@(varargin) obs;
o=struct('debug',false,'alg','WLS','solver','backslash','regularizerType','no', ...
    'gammaReg',0,'filter','no','stopCrit',struct('tol_1',.025,'tol_2',.025,'Max_it',maxit+1));
initial=0.8*beta;
[estimate,it,history,flag]=DIDIM_identification(r,b,ex,1,.8*xhi,initial,o);
history=history(:,1:it);
save('-mat7-binary',args{2},'history','flag','estimate','initial','beta');
% Reuse BIRDy's own forward dynamics for the common angle score.
c=r.controlParameters; lim=r.physicalConstraints;
for idx=1:2
    param=history(:,1+(idx-1)*(it-1));
    [~,state,~]=integrateClosedLoopDynamics([ddqref;dqref;qref],param,r.name,...
       r.numericalParameters.Geometry,r.numericalParameters.Gravity,b.t_i,b.t_f,...
       b.nbCtrlSamples,b.nbSamples,c.Kp,c.Ki,c.Kd,c.Ktau,c.antiWindup,...
       lim.limQ_L,lim.limQ_U,lim.limQp_L,lim.limQp_U,lim.limQpp_L,lim.limQpp_U,...
       lim.limTau_L,lim.limTau_U,b.integrationAlgorithm);
    pred(:,:,idx)=state(7:12,:)';
end
save('-mat7-binary',args{2},'history','flag','estimate','initial','beta','pred');
