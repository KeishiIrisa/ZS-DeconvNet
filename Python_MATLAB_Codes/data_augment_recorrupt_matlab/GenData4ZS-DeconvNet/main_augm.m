script_dir = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(script_dir, '..', 'XxUtils')));
data_folder = '/Volumes/Public/DeepLearningData/151_KI_super-reso/datasets/exp1_mito/mito_ch3_raw_tiff';
save_path = '/Volumes/Public/DeepLearningData/151_KI_super-reso/datasets/exp1_mito/data_dir/trainset/';
DataAugmFor3D(data_folder, save_path);
