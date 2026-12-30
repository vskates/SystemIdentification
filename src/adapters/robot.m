if exist('decimate','file')==0, pkg load signal; end
addpath(genpath('upstream/birdy/Utils'),genpath('upstream/birdy/Benchmark/Robot_Identification_Algorithms'));
addpath('models/rv2sq/birdy','.deps/compat');
r=RV2SQ(struct('loadSymbolic',false,'noiseLevel','standardNoise'));
xhi=r.numericalParameters.Xhi;
beta=Regressor_Beta_RV2SQ(xhi);
r.paramVectorSize=numel(beta);
