script_dir = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(script_dir, '..', 'XxUtils')));

% Set only this path to your local dataset/model folder.
data_dir = '/path/to/your/data_dir';

dxy = 100;    % nm
dz = 250;     % nm
SizeXY = 31;  % odd
SizeZ = 17;   % odd
lamd = 572;   % nm
NA = 1.15;
RI = 1.333;

if ~exist(data_dir, 'dir')
    mkdir(data_dir);
end
FileName = fullfile(data_dir, 'SimulatedPSF_572nm_NA1p15_RI1p333_31x31x17.tif');

XxPSFGenerator(dxy, dz, SizeXY, SizeZ, lamd, NA, RI, FileName);
