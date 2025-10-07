import PySimpleGUI as sg
import numpy as np
from Function import preprocessing1, feature_extraction, Analysis, KF_Analysis, main_plot, main_Plot
from ReliefF import ReliefF
from imblearn.over_sampling import SMOTE
import tensorflow as tf

options = tf.data.Options()
options.experimental_distribute.auto_shard_policy = tf.data.experimental.AutoShardPolicy.OFF

choose = sg.PopupYesNo("Do you want complete execution ?")
if choose == "Yes":
    feature_extraction()
    feat = np.load("NewDataset\\Feature.npy")
    lab = np.load("NewDataset\\Label.npy")
    Analysis(feat, lab)
    KF_Analysis(feat, lab)
    main_Plot(1)
else:
    main_plot(1)
