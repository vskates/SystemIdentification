source('adapters/robot.m');
geom=r.numericalParameters.Geometry; g=r.numericalParameters.Gravity;
function a=kernels(geom,g,beta)
  rand('seed',56); a=[];
  for k=1:8
    q=rand(6,1); v=rand(6,1)-0.5; acc=rand(6,1);
    M=Inertia_M_Beta_RV2SQ(q,geom,beta);
    h=CorCen_h_Beta_RV2SQ(q,v,geom,g,beta);
    Y=Regressor_Y_RV2SQ(q,v,acc,geom,g);
    assert(norm(Y*beta-M*acc-h)<1e-8);
    a=[a;M(:);h;Y(:)];
  end
end
a=kernels(geom,g,beta);
addpath('.deps/mex','-begin');
clear Inertia_M_Beta_RV2SQ CorCen_h_Beta_RV2SQ Regressor_Y_RV2SQ
which Inertia_M_Beta_RV2SQ
assert(exist('Inertia_M_Beta_RV2SQ', 'file')==3);
b=kernels(geom,g,beta);
disp(max(abs(a-b)));assert(max(abs(a-b))<1e-10);
