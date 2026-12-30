% Re-evaluate the estimators using the same unmodified closed-loop BIRDy solver.
args=argv(); load(args{1}); source('adapters/robot.m');
if exist('.deps/mex/Inertia_M_Beta_RV2SQ.mex','file'),addpath('.deps/mex','-begin');end
c=r.controlParameters; lim=r.physicalConstraints;
for idx=1:columns(params)
    vec=params(:,idx);
    if numel(vec)==52
        param=vec;
    else
        c.Kp=diag(vec(1:6)); c.Kd=diag(vec(7:12));
        current=xhi;
        if numel(vec)==18, current(11:13:end)=vec(13:18); end
        param=Regressor_Beta_RV2SQ(current);
    end
    [~,state,~]=integrateClosedLoopDynamics([ddqref;dqref;qref],param,r.name,...
       r.numericalParameters.Geometry,r.numericalParameters.Gravity,t(1),t(end),...
       columns(qref),numel(t),c.Kp,c.Ki,c.Kd,c.Ktau,c.antiWindup,...
       lim.limQ_L,lim.limQ_U,lim.limQp_L,lim.limQp_U,lim.limQpp_L,lim.limQpp_U,...
       lim.limTau_L,lim.limTau_U,'rk1');
    predictions(:,:,idx)=state(7:12,:)';
end
save('-mat7-binary',args{2},'predictions');
