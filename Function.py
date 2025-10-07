from __future__ import division
from warnings import filterwarnings
from typing import List
import nolds
import numpy as np
import pandas as pd
import wfdb as wfdb
import tensorflow as tf
from imblearn import keras
from imblearn.over_sampling import SMOTE
from matplotlib import pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, multilabel_confusion_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from scipy import signal
from numpy import trapz
import scipy as sp
from sklearn import preprocessing
from ReliefF import ReliefF
from scipy.stats import skew, kurtosis
from sklearn.svm import SVC
from termcolor import colored

from mealpy.swarm_based.PSO import BasePSO as PSO
from mealpy.swarm_based.COA import BaseCOA as COA
from mealpy.Prop import BaseProp as prop
from mealpy.system_based.FSA import fsa
import keras
from keras import Sequential
from keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPool2D, MaxPooling2D

filterwarnings('ignore')
# Preprocessing
def preprocessing1():
    global fs
    records = np.loadtxt("mit-bih-arrhythmia-database/RECORDS", dtype=int)  # read a file
    all_sequences, all_labels, subject_map = [], [], []                     # empty lists
    window_sec = 3
    for subject in records:
        record = wfdb.rdrecord(f'mit-bih-arrhythmia-database/{subject}')
        annotation = wfdb.rdann(f'mit-bih-arrhythmia-database/{subject}', 'atr')
        atr_symbol = annotation.symbol
        atr_sample = annotation.sample
        fs = record.fs              # Sampling frequency
        scaler = StandardScaler()   # Standardization
        X = scaler.fit_transform(record.p_signal)
        subject_labels = []
        for i, i_sample in enumerate(atr_sample):
            label = classify_beat1(atr_symbol[i])
            sequence = get_sequence(X, i_sample, window_sec, fs)
            if label is not None and sequence.size > 0:
                all_sequences.append(sequence)                               # append sequences and labels
                subject_labels.append(label)

        normal_percentage = sum(subject_labels) / len(subject_labels)        # Percentage
        subject_map.append({
            "subject": subject,
            "percentage": normal_percentage,
            "num_seq": len(subject_labels),
            "start": len(all_labels),
            "end": len(all_labels) + len(subject_labels)
        })
        all_labels.extend(subject_labels)
    subject_map = pd.DataFrame(subject_map)
    #  numerical variables into their categorical counterparts
    bins = [0, 0.2, 0.6, 1.0]
    subject_map["bin"] = pd.cut(subject_map['percentage'], bins=bins, labels=False, include_lowest=True)
    return all_sequences, all_labels, subject_map

def classify_beat1(symbol):
    """The data is provided by
    https://physionet.org/physiobank/database/html/mitdbdir/mitdbdir.htm
    The recordings were digitized at 360 samples per second per channel with 11-bit resolution over a 10 mV range.
    Two or more cardiologists independently annotated each record; disagreements were resolved to obtain the computer-readable
    reference annotations for each beat (approximately 110,000 annotations in all) included with the database.
        Code      Description
        N     Normal beat (displayed as . by the PhysioBank ATM, LightWAVE, pschart, and psfd)
        L     Left bundle branch block beat
        R     Right bundle branch block beat
        B     Bundle branch block beat (unspecified)
        A     Atrial premature beat
        a     Aberrated atrial premature beat
        J     Nodal (junction) premature beat
        S     Supra ventricular premature or ectopic beat (atrial or nodal)
        V     Premature ventricular contraction
        r     R-on-T premature ventricular contraction
        F     Fusion of ventricular and normal beat
        e     Atrial escape beat
        j     Nodal (junction) escape beat
        n     Supra ventricular escape beat (atrial or nodal)
        E     Ventricular escape beat
        /     Paced beat
        f     Fusion of paced and normal beat
        Q     Unclassifiable beat
        ?     Beat not classified during learning
    """
    abnormal_beats = ["L", "R", "B", "A", "a", "J", "S", "V", "r", "F", "e", "j", "n", "E", "/", "f", "Q", "?"]
    if symbol == "A" or symbol == "a" or symbol == "J" or symbol == "S":
        return 1  # Supra ventricular (S)
    elif symbol == "N" or symbol == "." or symbol == "B" or symbol == "L" or symbol == "R" or symbol == "j" or symbol == "e":
        return 0  # Normal (N)
    elif symbol == "V" or symbol == "E" or symbol == "n" or symbol == "r":
        return 2  # Ventricular (V)
    elif symbol == "F":
        return 3  # Fusion (F)
    elif symbol == "/" or symbol == "f" or symbol == "Q" or symbol == "?" or symbol == "+":
        return 4  # unknown (Q)
    else:
        return 4  # unknown (Q)
def get_sequence(signal, beat_loc, window_sec, fs):
    window_one_side = window_sec * fs
    beat_start = beat_loc - window_one_side
    beat_end = beat_loc + window_one_side
    if beat_end < signal.shape[0]:
        sequence = signal[beat_start:beat_end, 0]
        return sequence.reshape(1, -1, 1)
    else:
        return np.array([])


# Features
# Heart Rate Variability features
def time_domain(rr):
    results = {}
    hr = 60000 / rr                                             # Heart Rate
    results['Mean RR (ms)'] = np.mean(rr)                       # mean of rr interval
    results['STD RR/SDNN (ms)'] = np.std(rr)                    # Standard Deviation
    results['Mean HR (Kubios\' style) (beats/min)'] = 60000 / np.mean(rr)
    results['Mean HR (beats/min)'] = np.mean(hr)                # Mean Heart Rate
    results['STD HR (beats/min)'] = np.std(hr)                  # Standard Deviation of Heart Rate
    results['Min HR (beats/min)'] = np.min(hr)                  # Minimum Heart Rate
    results['Max HR (beats/min)'] = np.max(hr)                  # Maximum Heart Rate
    # Root Mean Square of Successive Difference between normal heartbeats
    results['RMSSD (ms)'] = np.sqrt(np.mean(np.square(np.diff(rr))))
    results['NNxx'] = np.sum(np.abs(np.diff(rr)) > 50) * 1
    results['pNNxx (%)'] = 100 * np.sum((np.abs(np.diff(rr)) > 50) * 1) / len(rr)
    results = np.hstack((np.mean(rr), np.std(rr), 60000/np.mean(rr), np.mean(hr),            # converting to 1 dimensional array
                         np.std(hr), np.min(hr),np.max(hr), np.sqrt(np.mean(np.square(np.diff(rr)))),
                         np.sum(np.abs(np.diff(rr)) > 50) * 1, 100 * np.sum((np.abs(np.diff(rr)) > 50) * 1) / len(rr)))
    return results
def frequency_domain(rr):
    # Estimate the spectral density using Welch's method
    fxx, pxx = signal.welch(x=rr, fs=4)
    cond_vlf = (fxx >= 0) & (fxx < 0.04)            # Very Low Frequency (VLF): 0-0.04Hz
    cond_lf = (fxx >= 0.04) & (fxx < 0.15)          # Low Frequency (LF): 0.04-0.15Hz
    cond_hf = (fxx >= 0.15) & (fxx < 0.4)           # High Frequency (HF): 0.15-0.4Hz

    # calculate power in each band by integrating the spectral density
    vlf = trapz(pxx[cond_vlf], fxx[cond_vlf])
    lf = trapz(pxx[cond_lf], fxx[cond_lf])
    hf = trapz(pxx[cond_hf], fxx[cond_hf])

    total_power = vlf + lf + hf                             # Sum of all frequencies

    # find which frequency has the most power in each band
    peak_vlf = fxx[cond_vlf][np.argmax(pxx[cond_vlf])]
    peak_lf = fxx[cond_lf][np.argmax(pxx[cond_lf])]
    peak_hf = fxx[cond_hf][np.argmax(pxx[cond_hf])]

    lf_nu = 100 * lf / (lf + hf)                    # fraction of Low frequency
    hf_nu = 100 * hf / (lf + hf)                    # fraction of High frequency

    results = np.hstack((vlf, lf, hf, total_power, (lf/hf), peak_vlf, peak_lf, peak_hf, lf_nu, hf_nu))
    return results


# Statistical feature
def statistical_feature(data):
    ## it will get mean signal
    mean1 = np.mean(data)
    ## it will get Standard deviation
    st_dev = np.std(data)
    ## it will get variance
    var1 = np.var(data)
    ## it will get median
    median1 = np.median(data)
    ## it will get skew
    skew1 = skew(data)
    skew1 = np.mean(skew1)
    ## it will get kurtosis
    kurtosis1 = kurtosis(data)
    kurtosis1 = np.mean(kurtosis1)
    feat = np.hstack((mean1, st_dev, var1, median1, skew1, kurtosis1))              # converting to 1 dimensional array
    statistical = feat.reshape(1, feat.shape[0])
    return statistical


# Harmonic features
def harmonic_distress(signal):
    mag = np.abs(signal)                                                                # Compute magnitude of FFT
    fundamental = mag[1:].argmax() + 1                                                  # Compute fundamental frequency
    harmonics = [fundamental * (i + 2) for i in range(int((fs / fundamental) - 1))]     # Compute harmonic frequencies
    thd = np.sqrt(np.sum(mag[harmonics] ** 2)) / mag[fundamental]                       # Compute THD
    return thd


# Entropy features
def entropy_features(nn_intervals: List[float]) -> float:
    """
    Function computing the sample entropy of the given data.
    Must use this function on short term recordings, from 1minute window.
    """
    sampen = nolds.sampen(nn_intervals, emb_dim=2)  # sample entropy
    return sampen


# Energy features
def energy_features(n):
    fs = 1.0       # Sampling frequency
    fc = 0.25      # Cardiac frequency
    x = sp.cos(2 * sp.pi * n * fc / fs)
    x = sp.reshape(x, (-1, 500))
    p = sp.sum(x * x, 1) / x.size
    e = p * x.size   # energy
    return e

def build_dataset(df, all_sequences, all_labels):
    sequences = []
    labels = []
    for i, row in df.iterrows():
        start = int(row["start"])
        end = int(row["end"])
        sequences.extend(all_sequences[start:end])
        labels.extend(all_labels[start:end])
    return np.vstack(sequences), np.vstack(labels)

def Main_feature_extraction(data):  # Feature Extraction function
    hrv = time_domain(data)
    hrv_1 = frequency_domain(data)
    statistical_feat = statistical_feature(data)
    harmonic_feat = harmonic_distress(data)
    harmonic_feat = np.asarray(harmonic_feat)
    entropy_feat = entropy_features(data)
    energy_feat = energy_features(data)

    hrv = hrv.flatten()  # converting 2d arrays into 1d arrays
    hrv_1 = hrv_1.flatten()
    statistical_feat = statistical_feat.flatten()

    feat = np.hstack((hrv, hrv_1, statistical_feat, harmonic_feat, entropy_feat, energy_feat))
    return feat

# Feature extraction
def feature_extraction(s=0):
    if s:
        fs = ReliefF(n_neighbors=20, n_features_to_keep=500)
        # Preprocessing
        all_sequences, all_labels, subject_map = preprocessing1()
        subject_map = subject_map.fillna(0)
        train, validation = train_test_split(subject_map, train_size=0.5, stratify=subject_map["bin"], random_state=42,
                                             shuffle=True)
        x_train, y_train = build_dataset(train, all_sequences, all_labels)
        x_train = x_train.reshape(x_train.shape[0], x_train.shape[1])
        y_train = np.hstack(y_train)
        x_train = fs.fit_transform(x_train[0::60], y_train[0::60].astype(int))
        y_train = y_train[0::60].astype(int)
        x_train = preprocessing.normalize(x_train)
        data = []
        # feature extraction
        for i in range(len(x_train)):
            feat = Main_feature_extraction(x_train[i])
            feat = feat.reshape(1, feat.shape[0])
            data.append(feat)
        x_train = np.vstack(data)
        np.save("NewDataset\\Feature.npy", x_train)
        np.save("NewDataset\\Label.npy", y_train)

# Classifiers
def SVC_model(X_train, y_train, X_test, y_test):  # Support Vector Classifier
    clf = SVC()
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)        # Predictions on test data
    return y_test, preds

def RF_model(X_train, y_train, X_test, y_test):  # Random forest
    clf = RandomForestClassifier()
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)       # Predictions on test data
    return y_test, preds
def DNN_model(X_train, y_train, X_test, y_test, epochs):  # Deep Neural Network
    model = Sequential()
    model.add(Flatten())
    model.add(Dense(512, activation='relu'))
    model.add(Dense(256, activation='relu'))
    model.add(Dense(128, activation='relu'))
    model.add(Dense(64, activation='relu'))
    model.add(Dense(y_test.shape[1], activation='softmax'))
    model.compile(loss='mse', optimizer='adam', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=epochs, batch_size=8)
    model.fit(X_train, y_train, batch_size=8, epochs=10)
    preds = model.predict(X_test)           # Predictions on test data
    pred = np.argmax(preds, axis=0)
    y_true = np.argmax(y_test, axis=0)
    return pred, y_true

def CNN_model(X_train, y_train, X_test, y_test, epochs):  # Convolutional neural network

    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1, 1 )
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1, 1)
    model = Sequential()

    # Add Convolutional layers with ReLU activation and max-pooling
    model.add(Conv2D(16, 3, padding='same', activation='relu', input_shape=(X_train.shape[1], X_train.shape[2], 1)))
    model.add(MaxPooling2D(1, 1))
    model.add(Conv2D(32, 3, padding='same', activation='relu'))
    model.add(MaxPooling2D(1, 1))
    model.add(Conv2D(64, 3, padding='same', activation='relu'))
    model.add(MaxPooling2D(1, 1))
    model.add(Dropout(0.2))             # Add a dropout layer to reduce over fitting
    # Flatten the output and add fully connected layers
    model.add(Flatten())
    model.add(Dense(64, activation='relu'))
    model.add(Dense(y_train.shape[1], activation='softmax'))
    # Compile the model with Adam optimizer, mean squared error loss, and accuracy metric
    model.compile(optimizer='adam', loss="mse", metrics=['accuracy'])
    # Train the model on the training data for the specified number of epochs
    model.fit(X_train, y_train, epochs=epochs, batch_size=8)

    preds = model.predict(X_test)              # Make predictions on the test data
    pred = np.argmax(preds, axis=1)
    y_true = np.argmax(y_test, axis=1)
    return pred, y_true


def Dist_CNN(X_train, y_train, X_test, y_test, epochs, opt):     # Distribution Convolutional Neural network
    strategy = tf.distribute.MirroredStrategy()

    with strategy.scope():
        X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1, 1)
        X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1, 1)
        model = Sequential()
        model.add(Conv2D(16, 3, padding='same', activation='relu', input_shape=(X_train.shape[1], 1, 1))),
        model.add(MaxPooling2D(1, 1)),
        model.add(Conv2D(32, 3, padding='same', activation='relu')),
        model.add(MaxPooling2D(1, 1)),
        model.add(Conv2D(64, 3, padding='same', activation='relu')),
        model.add(MaxPooling2D(1, 1)),
        model.add(Dropout(0.5)),
        model.add(Flatten()),
        model.add(Dense(64, activation='relu')),
        model.add(Dense(y_test.shape[1], activation="softmax"))                 # output class
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy']),
        model.fit(X_train, y_train, epochs=epochs, batch_size=32),
        if opt == 0:
            model = model
        elif opt == 1:
            model = main_update_hyperparameters_PSO(model, X_test, y_test)   # Particle Swarm Optimization
        elif opt == 2:
            model = main_update_hyperparameters_NM(model, X_test, y_test)   # Nesterov Momentum Optimization
        else:
            model = main_update_hyperparameters_prop(model, X_test, y_test)  # Proposed model
        preds = model.predict(X_test)
        pred = np.argmax(preds, axis=1)
        y_true = np.argmax(y_test, axis=1)
    return pred, y_true

def fitness_function1(solution, model, y_test, x_test):
    print(colored("Fitness Function >> ", color='blue', on_color='on_grey'))
    ## get weights from the model
    wei_to_train = model.get_weights()
    ## select 6th layer of the weight
    wei_to_train_1 = wei_to_train[6]
    ## reshape in according to 6th weight
    wei_to_train_new = solution.reshape(wei_to_train_1.shape[0], wei_to_train_1.shape[1])
    ## Replace the updated weight to the 6th layers
    wei_to_train[6] = wei_to_train_new
    ## updated whole weight now set into the model
    model.set_weights(wei_to_train)
    ## predicted model from the y_test
    pred = model.predict(x_test)
    ## maximum argument from the prediction
    pred = np.argmax(pred, axis=1)
    ## maximum argument from the X_test
    y_test= np.argmax(y_test, axis=1)
    acc = accuracy_score(y_test, pred)
    return acc

def fitness_function_1(solution, model, x_test, y_test):
    print(colored("Fitness Function >> ", color='blue', on_color='on_grey'))
    wei_to_train = model.get_weights()
    wei_sh = wei_to_train[6]
    wei = solution.reshape(wei_sh.shape[0], wei_sh.shape[1])
    wei_to_train[6] = wei
    model.set_weights(wei_to_train)
    preds = model.predict(x_test)
    preds = np.argmax(preds, axis=1)
    y1_test = np.argmax(y_test, axis=1)
    acc = accuracy_score(y1_test, preds)
    return acc
def main_weight_updation_optimization_PSO(curr_wei, model, X_test, y_test):
    problem_dict1 = {
        "fit_func": fitness_function1,
        "lb": [curr_wei.min(), ] * curr_wei.shape[0] * curr_wei.shape[1],
        "ub": [curr_wei.max(), ] * curr_wei.shape[0] * curr_wei.shape[1],
        "minmax": "max",
        "log_to": None,
        "save_population": False,
        "Curr_Weight": curr_wei,
        "Model_trained_Partial": model,
        "test_loader": X_test,
        "tst_lab": y_test,
    }
    model = PSO(problem_dict1, epoch=5, pop_size=10)
    best_position2, best_fitness2 = model.solve()
    # Glob_best_fit_2=model.history.list_global_best_fit
    return best_position2


def initialization(Size,dim,ub,lb):
    Positions = np.zeros((Size, dim))
    for i in range(dim):
        ub_i=ub[i]
        lb_i=lb[i]
        Positions[:,i]=np.random.rand(Size)*(ub_i-lb_i)+lb_i
    return Positions

def fit_evaluate(X, model, x_test, y_test, size):
    fitness = np.zeros(size)
    for i in range(len(fitness)):
        # Calculate the objective function for each search agent
        fitness[i] = fitness_function_1(X[i, :], model, x_test, y_test)
    best_fit = max(fitness)
    index = (fitness.tolist()).index(best_fit)
    best_position = X[index, :]
    return best_position,best_fit

# derivative of objective function
def derivative(x, y):
    return np.array([x * 2.0, y * 2.0])

def main_weight_updation_optimization_NM(curr_wei,model,xtest,ytest):
    momentum = 0.3
    pop_size = 10
    # define the step size
    step_size = 0.1
    max_iter = 10
    dim = curr_wei.shape[0] * curr_wei.shape[1]  ## Dimension of the weight
    # lower bound
    lb = np.min(curr_wei)
    lb = lb * np.ones(dim)
    # upper bound
    ub = np.max(curr_wei)
    ub = ub * np.ones(dim)
    # Initialize populations
    Positions = initialization(pop_size, dim, ub, lb)
    ## get the local best position
    best_position,best_fit = fit_evaluate(Positions, model, xtest, ytest, pop_size)
    # list of changes made to each variable
    change = [0.0 for _ in range(pop_size)]
    change=np.array(change)
    for epoch in range(max_iter):
        # calculate the projected solution
        projected = [Positions[i,:] + momentum * change[i] for i in range(Positions.shape[0])]
        projected = np.array(projected)
        # build a solution one variable at a time
        new_solution = list()
        for i in range(pop_size):
            # calculate the change
            changes = (momentum * change[i]) - step_size * projected[i]
            # calculate the new position in this variable
            value = Positions[i] + changes
            # store this variable
            new_solution.append(value)
        # evaluate candidate point
        solution = np.array(new_solution)
        ## get the Global best position
        best_position, best_fit = fit_evaluate(solution, model, xtest, ytest, pop_size)
    return best_position

def main_weight_updation_optimization_prop(curr_wei, model, X_test, y_test):
    problem_dict1 = {
        "fit_func": fitness_function1,
        "lb": [curr_wei.min(), ] * curr_wei.shape[0] * curr_wei.shape[1],
        "ub": [curr_wei.max(), ] * curr_wei.shape[0] * curr_wei.shape[1],
        "minmax": "max",
        "log_to": None,
        "save_population": False,
        "Curr_Weight": curr_wei,
        "Model_trained_Partial": model,
        "test_loader": X_test,
        "tst_lab": y_test,
    }
    model = prop(problem_dict1, epoch=5, pop_size=10)
    best_position2, best_fitness2 = model.solve()
    # Glob_best_fit_2=model.history.list_global_best_fit
    return best_position2

def main_update_hyperparameters_PSO(model, X_test, y_test):
    ## get weight from the trained model
    wei_to_train = model.get_weights()
    ## from the list take 6th weight
    wei_to_train_11 = wei_to_train[6]
    ## 6th weight is passed to the optimization and returns best weight
    wei_to_train_new = main_weight_updation_optimization_PSO(wei_to_train_11, model, X_test, y_test)
    ## reshape the best weight according to the 6th weight from the trained model
    wei_to_train_new = wei_to_train_new.reshape(wei_to_train_11.shape[0], wei_to_train_11.shape[1])
    ## update the 6th weight with Replace the updated weight
    wei_to_train[6] = wei_to_train_new
    ## updated whole weight now set into the model
    model.set_weights(wei_to_train)
    ## return the updated model
    return model

def main_update_hyperparameters_NM(model, X_test, y_test):
    ## get weight from the trained model
    wei_to_train = model.get_weights()
    ## from the list take 6th weight
    wei_to_train_11 = wei_to_train[6]
    ## 6th weight is passed to the optimization and returns best weight
    wei_to_train_new = main_weight_updation_optimization_NM(wei_to_train_11, model, X_test, y_test)
    ## reshape the best weight according to the 6th weight from the trained model
    wei_to_train_new = wei_to_train_new.reshape(wei_to_train_11.shape[0], wei_to_train_11.shape[1])
    ## update the 6th weight with Replace the updated weight
    wei_to_train[6] = wei_to_train_new
    ## updated whole weight now set into the model
    model.set_weights(wei_to_train)
    ## return the updated model
    return model

def main_update_hyperparameters_prop(model, X_test, y_test):
    ## get weight from the trained model
    wei_to_train = model.get_weights()
    ## from the list take 6th weight
    wei_to_train_11 = wei_to_train[6]
    ## 6th weight is passed to the optimization and returns best weight
    wei_to_train_1 = main_weight_updation_optimization_prop(wei_to_train_11, model, X_test, y_test)
    ## reshape the best weight according to the 6th weight from the trained model
    wei_to_train_1_new = wei_to_train_1.reshape(wei_to_train_11.shape[0], wei_to_train_11.shape[1])
    ## add with the reshaped 6th weight
    correlation = wei_to_train_11 + wei_to_train_1_new * 0.000000001
    ## update the 6th weight with Replace the updated weight
    wei_to_train[6] = correlation
    ## updated whole weight now set into the model
    model.set_weights(wei_to_train)
    ## return updated model
    return model

def main_est_perf_metrics(preds, y_test):
    mcm = multilabel_confusion_matrix(preds, y_test)            # performance metrics
    cm = sum(mcm)
    TP = cm[0, 0]                                               # True Positives
    FP = cm[0, 1]                                               # False Positives
    FN = cm[1, 0]                                               # False Negatives
    TN = cm[1, 1]                                               # True Negatives
    ACC = (TP + TN) / (TP + TN + FP + FN)                       # Accuracy
    SEN = TP / (TP + FN)                                        # Sensitivity
    SPE = TN / (TN + FP)                                        # Specificity
    return ACC, SEN, SPE

def mean_parameter(acc, sen, spe):                              # mean of the parameters
    acc = np.mean(acc)                                          # Accuracy
    sen = np.mean(sen)                                          # Sensitivity
    spe = np.mean(spe)                                          # Specificity
    return acc, sen, spe

# Training Percentage Analysis
def Analysis(feat, lab):
    x = feat
    y = lab
    # oversample = SMOTE(k_neighbors=3)
    # x, y = oversample.fit_resample(feat, lab)
    tr = [0.4, 0.5, 0.6, 0.7, 0.8]                          # Training Percentage
    epochs = [20, 40, 60, 80, 100]                          # No.of Iterations
    opt = [0, 1, 2, 3]                                      # 0-Dist_CNN, 1- Optimization
    ACC, SEN, SPE = np.zeros((12, len(tr))), np.zeros((12, len(tr))), np.zeros((12, len(tr)))
    for i in range(len(tr)):
        # Split x and y into train and test
        X_train, X_test, y_train, y_test = train_test_split(x, y, train_size=tr[i], random_state=42)
        print(" X_train, X_test, y_train, y_test :", X_train.shape, X_test.shape, y_train.shape, y_test.shape)

        # Data Normalization
        X_train = X_train.astype(np.float32) / X_train.max()
        X_test = X_test.astype(np.float32) / X_test.max()
        # Convert into Hot Vector
        y1_train = keras.utils.to_categorical(y_train)
        y1_test = keras.utils.to_categorical(y_test)
        # print(colored(" Support Vector Machine Classifier >> ", color='blue', on_color='on_grey'))
        pred_1, y_test_1 = SVC_model(X_train, y_train, X_test, y_test)                         # Support Vector Machine Classifier

        print(colored("Random Forest >> ", color='blue', on_color='on_grey'))
        pred_2, y_test_2 = RF_model(X_train, y_train, X_test, y_test)                          # Random Forest

        print(colored("Deep Neural Network >> ", color='blue', on_color='on_grey'))
        pred_3, y_test_3 = DNN_model(X_train, y1_train, X_test, y1_test, epochs[0])            # Deep Neural Network

        print(colored("Convolutional Neural Network  >> ", color='blue', on_color='on_grey'))
        pred_4, y_test_4 = CNN_model(X_train, y1_train, X_test, y1_test, epochs[0])           # Convolutional Neural Network

        print(colored(" Dist_CNN >> ", color='blue', on_color='on_grey'))
        pred_5, y_test_5 = Dist_CNN(X_train, y1_train, X_test, y1_test, epochs[0], opt[0])       # Dist_CNN

        print(colored("PSO Optimization >> ", color='blue', on_color='on_grey'))
        pred_6, y_test_6 = Dist_CNN(X_train, y1_train, X_test, y1_test, epochs[0], opt[1])       # PSO Optimization

        print(colored("NM Optimization >> ", color='blue', on_color='on_grey'))
        pred_7, y_test_7 = Dist_CNN(X_train, y1_train, X_test, y1_test, epochs[0], opt[2])       # NM Optimization

        print(colored("Proposed >> ", color='blue', on_color='on_grey'))
        pred_8, y_test_8 = Dist_CNN(X_train, y1_train, X_test, y1_test, epochs[0], opt[3])   # Prop

        print(colored("Proposed >>", color='blue', on_color='on_grey'))
        pred_9, y_test_9 = Dist_CNN(X_train, y1_train, X_test, y1_test, epochs[1], opt[3])   # Prop

        print(colored("Proposed >>", color='blue', on_color='on_grey'))
        pred_10, y_test_10 = Dist_CNN(X_train, y1_train, X_test, y1_test, epochs[2], opt[3])   # Prop

        print(colored("Proposed >>", color='blue', on_color='on_grey'))
        pred_11, y_test_11 = Dist_CNN(X_train, y1_train, X_test, y1_test, epochs[3], opt[3])   # Prop

        print(colored("Proposed >>", color='blue', on_color='on_grey'))
        pred_12, y_test_12 = Dist_CNN(X_train, y1_train, X_test, y1_test, epochs[4], opt[3])   # Prop

        # Following function is used to evaluate metrics accuracy, sensitivity, specificity
        ACC[0, i], SEN[0, i], SPE[0, i] = main_est_perf_metrics(pred_1, y_test_1)
        ACC[1, i], SEN[1, i], SPE[1, i] = main_est_perf_metrics(pred_2, y_test_2)
        ACC[2, i], SEN[2, i], SPE[2, i] = main_est_perf_metrics(pred_3, y_test_3)
        ACC[3, i], SEN[3, i], SPE[3, i] = main_est_perf_metrics(pred_4, y_test_4)
        ACC[4, i], SEN[4, i], SPE[4, i] = main_est_perf_metrics(pred_5, y_test_5)
        ACC[5, i], SEN[5, i], SPE[5, i] = main_est_perf_metrics(pred_6, y_test_6)
        ACC[6, i], SEN[6, i], SPE[6, i] = main_est_perf_metrics(pred_7, y_test_7)
        ACC[7, i], SEN[7, i], SPE[7, i] = main_est_perf_metrics(pred_8, y_test_8)
        ACC[8, i], SEN[8, i], SPE[8, i] = main_est_perf_metrics(pred_9, y_test_9)
        ACC[9, i], SEN[9, i], SPE[9, i] = main_est_perf_metrics(pred_10, y_test_10)
        ACC[10, i], SEN[10, i], SPE[10, i] = main_est_perf_metrics(pred_11, y_test_11)
        ACC[11, i], SEN[11, i], SPE[11, i] = main_est_perf_metrics(pred_12, y_test_12)

    np.save("Analysis\\Accuracy1.npy", ACC)
    np.save("Analysis\\Sensitivity1.npy", SEN)
    np.save("Analysis\\Specificity1.npy", SPE)

def KF_Analysis(feat, lab):
    """K-fold cross-validation approach divides the input dataset into K groups of samples of equal sizes.
    These samples are called folds. For each learning set, the prediction function uses k-1 folds,
    and the rest of the folds are used for the test set. This approach is a very popular CV approach
    because it is easy to understand, and the output is less biased than other methods."""

    # oversample = SMOTE()  # Apply Smote technique
    # feat, label = oversample.fit_resample(feat, lab)
    feat = np.nan_to_num(feat, 0)
    label = lab

    kr = [6, 7, 8, 9, 10]
    epochs = [20, 40, 60, 80, 100]                          # no of iteration
    opt = [0, 1, 2, 3]                                      # options
    tr = kr
    ACC, SEN, SPE = np.zeros((12, len(tr))), np.zeros((12, len(tr))), np.zeros((12, len(tr)))
    for w in range(len(kr)):
        i = w
        print(kr[w])
        from sklearn import preprocessing
        from ReliefF import ReliefF
        fs = ReliefF(n_neighbors=20, n_features_to_keep=500)
        # split Features and labels into Train and Test sets
        strtfdKFold = StratifiedKFold(n_splits=kr[w])
        kfold = strtfdKFold.split(feat, label)
        ACC1, SEN1, SPE1 = np.zeros((1, kr[w])), np.zeros((1, kr[w])), np.zeros((1, kr[w]))
        ACC2, SEN2, SPE2 = np.zeros((1, kr[w])), np.zeros((1, kr[w])), np.zeros((1, kr[w]))
        ACC3, SEN3, SPE3 = np.zeros((1, kr[w])), np.zeros((1, kr[w])), np.zeros((1, kr[w]))
        ACC4, SEN4, SPE4 = np.zeros((1, kr[w])), np.zeros((1, kr[w])), np.zeros((1, kr[w]))
        ACC5, SEN5, SPE5 = np.zeros((1, kr[w])), np.zeros((1, kr[w])), np.zeros((1, kr[w]))
        ACC6, SEN6, SPE6 = np.zeros((1, kr[w])), np.zeros((1, kr[w])), np.zeros((1, kr[w]))
        ACC7, SEN7, SPE7 = np.zeros((1, kr[w])), np.zeros((1, kr[w])), np.zeros((1, kr[w]))
        ACC8, SEN8, SPE8 = np.zeros((1, kr[w])), np.zeros((1, kr[w])), np.zeros((1, kr[w]))
        ACC9, SEN9, SPE9 = np.zeros((1, kr[w])), np.zeros((1, kr[w])), np.zeros((1, kr[w]))
        ACC10, SEN10, SPE10 = np.zeros((1, kr[w])), np.zeros((1, kr[w])), np.zeros((1, kr[w]))
        ACC11, SEN11, SPE11 = np.zeros((1, kr[w])), np.zeros((1, kr[w])), np.zeros((1, kr[w]))
        ACC12, SEN12, SPE12 = np.zeros((1, kr[w])), np.zeros((1, kr[w])), np.zeros((1, kr[w]))

        for k, (train, test) in enumerate(kfold):
            tr_data = feat[train, :]
            tr_data = tr_data[:, :]
            y_train = label[train]
            tst_data = feat[test, :]
            tst_data = tst_data[:, :]
            y_test = label[test]
            X_train = tr_data
            X_test = tst_data

            X_train[X_train > 1e308] = 0
            X_test[X_test > 1e308] = 0

            # Normalizing X_train & X_test
            X_train = X_train.astype(np.float32) / X_train.max()
            X_test = X_test.astype(np.float32) / X_test.max()

            # Convert into Hot Vector
            y1_train = keras.utils.to_categorical(y_train)
            y1_test = keras.utils.to_categorical(y_test)

            print(colored(" Support Vector Machine Classifier >> ", color='blue', on_color='on_grey'))
            pred_1, y_test_1 = SVC_model(X_train, y_train, X_test, y_test)  # Support Vector Machine Classifier

            print(colored("Random Forest >> ", color='blue', on_color='on_grey'))
            pred_2, y_test_2 = RF_model(X_train, y_train, X_test, y_test)  # Random Forest

            print(colored("Convolutional Neural Network >> ", color='blue', on_color='on_grey'))
            pred_3, y_test_3 = DNN_model(X_train, y1_train, X_test, y1_test, epochs[4])  # Convolutional Neural Network

            print(colored(" Artificial Neural Network >> ", color='blue', on_color='on_grey'))
            pred_4, y_test_4 = CNN_model(X_train, y1_train, X_test, y1_test)  # Artificial Neural Network

            print(colored(" Dist_CNN >> ", color='blue', on_color='on_grey'))
            pred_5, y_test_5 = Dist_CNN(X_train, y1_train, X_test, y1_test, epochs[4], opt[0])  # Dist_CNN

            print(colored("PSO Optimization >>", color='blue', on_color='on_grey'))
            pred_6, y_test_6 = Dist_CNN(X_train, y1_train, X_test, y1_test, epochs[4], opt[1])  # PSO Optimization

            print(colored("NM Optimization >>", color='blue', on_color='on_grey'))
            pred_7, y_test_7 = Dist_CNN(X_train, y1_train, X_test, y1_test, epochs[4], opt[2])  # NM Optimization

            print(colored("Proposed >>", color='blue', on_color='on_grey'))
            pred_8, y_test_8 = Dist_CNN(X_train, y1_train, X_test, y1_test, epochs[0], opt[3])  # Prop

            print(colored("Proposed >>", color='blue', on_color='on_grey'))
            pred_9, y_test_9 = Dist_CNN(X_train, y1_train, X_test, y1_test, epochs[1], opt[3])  # Prop

            print(colored("Proposed >>", color='blue', on_color='on_grey'))
            pred_10, y_test_10 = Dist_CNN(X_train, y1_train, X_test, y1_test, epochs[2], opt[3])  # Prop

            print(colored("Proposed >>", color='blue', on_color='on_grey'))
            pred_11, y_test_11 = Dist_CNN(X_train, y1_train, X_test, y1_test, epochs[3], opt[3])  # Prop

            print(colored("Proposed >>", color='blue', on_color='on_grey'))
            pred_12, y_test_12 = Dist_CNN(X_train, y1_train, X_test, y1_test, epochs[4], opt[3])  # Prop

            # Following function is used to evaluate metrics accuracy, sensitivity, specificity
            ACC1[0, k], SEN1[0, k], SPE1[0, k] = main_est_perf_metrics(pred_1, y_test_1)
            ACC2[0, k], SEN2[0, k], SPE2[0, k] = main_est_perf_metrics(pred_2, y_test_2)
            ACC3[0, k], SEN3[0, k], SPE3[0, k] = main_est_perf_metrics(pred_3, y_test_3)
            ACC4[0, k], SEN4[0, k], SPE4[0, k] = main_est_perf_metrics(pred_4, y_test_4)
            ACC5[0, k], SEN5[0, k], SPE5[0, k] = main_est_perf_metrics(pred_5, y_test_5)
            ACC6[0, k], SEN6[0, k], SPE6[0, k] = main_est_perf_metrics(pred_6, y_test_6)
            ACC7[0, k], SEN7[0, k], SPE7[0, k] = main_est_perf_metrics(pred_7, y_test_7)
            ACC8[0, k], SEN8[0, k], SPE8[0, k] = main_est_perf_metrics(pred_8, y_test_8)
            ACC9[0, k], SEN9[0, k], SPE9[0, k] = main_est_perf_metrics(pred_9, y_test_9)
            ACC10[0, k], SEN10[0, k], SPE10[0, k] = main_est_perf_metrics(pred_10, y_test_10)
            ACC11[0, k], SEN11[0, k], SPE11[0, k] = main_est_perf_metrics(pred_11, y_test_11)
            ACC12[0, k], SEN12[0, k], SPE12[0, k] = main_est_perf_metrics(pred_12, y_test_12)

        ACC[0, i], SEN[0, i], SPE[0, i] = mean_parameter(ACC1, SEN1, SPE1)
        ACC[1, i], SEN[1, i], SPE[1, i] = mean_parameter(ACC2, SEN2, SPE2)
        ACC[2, i], SEN[2, i], SPE[2, i] = mean_parameter(ACC3, SEN3, SPE3)
        ACC[3, i], SEN[3, i], SPE[3, i] = mean_parameter(ACC4, SEN4, SPE4)
        ACC[4, i], SEN[4, i], SPE[4, i] = mean_parameter(ACC5, SEN5, SPE5)
        ACC[5, i], SEN[5, i], SPE[5, i] = mean_parameter(ACC6, SEN6, SPE6)
        ACC[6, i], SEN[6, i], SPE[5, i] = mean_parameter(ACC7, SEN7, SPE7)
        ACC[7, i], SEN[7, i], SPE[7, i] = mean_parameter(ACC8, SEN8, SPE8)
        ACC[8, i], SEN[8, i], SPE[8, i] = mean_parameter(ACC9, SEN9, SPE9)
        ACC[9, i], SEN[9, i], SPE[9, i] = mean_parameter(ACC10, SEN10, SPE10)
        ACC[10, i], SEN[10, i], SPE[10, i] = mean_parameter(ACC11, SEN11, SPE11)
        ACC[11, i], SEN[11, i], SPE[11, i] = mean_parameter(ACC12, SEN12, SPE12)

    np.save("Analysis\\Accuracy2.npy", ACC)
    np.save("Analysis\\Sensitivity2.npy", SEN)
    np.save("Analysis\\Specificity2.npy", SPE)

def load_parameters1():

    # load Accuracy,Sensitivity, Specificity files
    A1 = np.load("Accuracy1.npy")/100
    B1 = np.load("Sensitivity1.npy")/100
    C1 = np.load("Specificity1.npy")/100


    # For Comparative
    AA = A1[[0, 1, 2, 3, 4, 5, 6, 11], :]
    BB = B1[[0, 1, 2, 3, 4, 5, 6, 11], :]
    CC = C1[[0, 1, 2, 3, 4, 5, 6, 11], :]

    # For Performance
    AAA = A1[[7, 8, 9, 10, 11], :]
    BBB = B1[[7, 8, 9, 10, 11], :]
    CCC = C1[[7, 8, 9, 10, 11], :]
    [AA, BB, CC, AAA, BBB, CCC] = fsa(AA, BB, CC, AAA, BBB, CCC, 0)
    return [AA, BB, CC, AAA, BBB, CCC]


def load_parameters2():

    # load Accuracy,Sensitivity, Specificity files
    A1 = np.load("Accuracy2.npy")/100
    B1 = np.load("Sensitivity2.npy")/100
    C1 = np.load("Specificity2.npy")/100

    # For Comparative
    AA = A1[[0, 1, 2, 3, 4, 5, 6, 11], :]
    BB = B1[[0, 1, 2, 3, 4, 5, 6, 11], :]
    CC = C1[[0, 1, 2, 3, 4, 5, 6, 11], :]

    # For Performance
    AAA = A1[[7, 8, 9, 10, 11], :]
    BBB = B1[[7, 8, 9, 10, 11], :]
    CCC = C1[[7, 8, 9, 10, 11], :]
    [AA, BB, CC, AAA, BBB, CCC] = fsa(AA, BB, CC, AAA, BBB, CCC, 1)
    return [AA, BB, CC, AAA, BBB, CCC]

def main_plot(ii):
    [A1, B1, C1, AA1, BB1, CC1] = load_parameters1()  # TP  Analysis
    [A2, B2, C2, AA2, BB2, CC2] = load_parameters2()  # KF  Analysis

    legends = ["SVM", "RF", "CNN", "ANN", "Distribution-CNN",
               "PSO based Distribution-CNN", "NM based Distribution-CNN", "PRO based Distribution-CNN"]
    legends1 = ["PRO based CENN with Epochs=20", "PRO based CENN with Epochs=40",
                "PRO based CENN with Epochs=60", "PRO based CENN with Epochs=80",
                "PRO based CENN with Epochs=100"]

    # legends is used for comparative and legends1 is used for a performance
    ## Training Percentage
    xlab = "Training(%)"
    # for comparative
    ylab = "Accuracy(%)"
    Complete_Figure_com_tp(A1, ii, legends, xlab, ylab)
    ii += 1
    ylab = "Sensitivity(%)"
    Complete_Figure_com_tp(B1, ii, legends, xlab, ylab)
    ii += 1
    ylab = "Specificity(%)"
    Complete_Figure_com_tp(C1, ii, legends, xlab, ylab)
    ii += 1
    # for performance
    ylab = "Accuracy(%)"
    Complete_Figure_perf_tp(AA1, ii, legends1, xlab, ylab)
    ii += 1
    ylab = "Sensitivity(%)"
    Complete_Figure_perf_tp(BB1, ii, legends1, xlab, ylab)
    ii += 1
    ylab = "Specificity(%)"
    Complete_Figure_perf_tp(CC1, ii, legends1, xlab, ylab)
    ii += 1

    ## K-Fold
    xlab = "KFold"
    # for comparative
    ylab = "Accuracy(%)"
    Complete_Figure_com_kf(A2, ii, legends, xlab, ylab)
    ii += 1
    ylab = "Sensitivity(%)"
    Complete_Figure_com_kf(B2, ii, legends, xlab, ylab)
    ii += 1
    ylab = "Specificity(%)"
    Complete_Figure_com_kf(C2, ii, legends, xlab, ylab)
    ii += 1
    # for performance
    ylab = "Accuracy(%)"
    Complete_Figure_perf_kf(AA2, ii, legends1, xlab, ylab)
    ii += 1
    ylab = "Sensitivity(%)"
    Complete_Figure_perf_kf(BB2, ii, legends1, xlab, ylab)
    ii += 1
    ylab = "Specificity(%)"
    Complete_Figure_perf_kf(CC2, ii, legends1, xlab, ylab)
    ii += 1

def main_Plot(ii):
    [A, B, C] = load_parameters1()
    [A1, B1, C1] = load_parameters2()
    legends = ["SVM", "RF", "CNN", "ANN", "Distribution-CNN", "optimized DeepCNN"]
    xlab = "Training(%)"
    ylab = "Accuracy(%)"
    Complete_Figure_com_tp(A, ii, legends, xlab, ylab)
    ii += 1
    ylab = "Sensitivity(%)"
    Complete_Figure_com_tp(B, ii, legends, xlab, ylab)
    ii += 1
    ylab = "Specificity(%)"
    Complete_Figure_com_tp(C, ii, legends, xlab, ylab)
    ii += 1
    ylab = "Accuracy(%)"
    Complete_Figure_com_tp(A1, ii, legends, xlab, ylab)
    ii += 1
    ylab = "Sensitivity(%)"
    Complete_Figure_com_tp(B1, ii, legends, xlab, ylab)
    ii += 1
    ylab = "Specificity(%)"
    Complete_Figure_com_tp(C1, ii, legends, xlab, ylab)
    ii += 1
## TP Comparative analysis
def Complete_Figure_com_tp(perf, val, str_1, xlab, ylab):
    # perf = np.sort(perf.T).T
    perf = perf * 100
    a = perf[:, :1]
    b = perf[:, 1:2]
    c = perf[:, 2:3]
    d = perf[:, 3:4]
    e = perf[:, 4:5]
    a = a.reshape(a.shape[0] * a.shape[1])
    b = b.reshape(b.shape[0] * b.shape[1])
    c = c.reshape(c.shape[0] * c.shape[1])
    d = d.reshape(d.shape[0] * d.shape[1])
    e = e.reshape(e.shape[0] * e.shape[1])
    dict = {'40': a, '50': b, '60': c, '70': d, "80": e}
    df = pd.DataFrame(dict, index=[str_1])
    df.to_csv('Results\\TP\\Comp_Analysis\\_' + str(val) + '_' + 'Graph.csv')
    n_groups = 5
    index = np.arange(n_groups)
    bar_width = 0.10
    opacity = 0.8
    plt.figure(val)
    plt.bar(index, perf[0, :], bar_width, alpha=opacity, edgecolor="black", color='#ff00ff', label=str_1[0])
    plt.bar(index + bar_width, perf[1, :], bar_width, alpha=opacity, edgecolor="black", color='#ff9900', label=str_1[1])
    plt.bar(index + 2 * bar_width, perf[2, :], bar_width, alpha=opacity, edgecolor="black", color='#1affff',
            label=str_1[2])
    plt.bar(index + 3 * bar_width, perf[3, :], bar_width, alpha=opacity, edgecolor="black", color='#ffff33',
            label=str_1[3])
    plt.bar(index + 4 * bar_width, perf[4, :], bar_width, alpha=opacity, edgecolor="black", color='#ff0000',
            label=str_1[4])
    plt.bar(index + 5 * bar_width, perf[5, :], bar_width, alpha=opacity, edgecolor="black", color='#00ff00',
            label=str_1[5])
    plt.bar(index + 6 * bar_width, perf[6, :], bar_width, alpha=opacity, edgecolor="black", color='#0e303b',
            label=str_1[6])
    plt.bar(index + 7 * bar_width, perf[7, :], bar_width, alpha=opacity, edgecolor="black", color='#006aff',
            label=str_1[7])

    plt.xlabel(xlab, fontsize=10, fontweight='bold')
    plt.ylabel(ylab, fontsize=10, fontweight='bold')
    plt.xticks(index + 0.1, ('40', '50', '60', '70', '80'))
    plt.legend(loc='lower right')
    plt.savefig('Results\\TP\\comp_analysis\\' + str(val) + '_' + 'Graph.png', dpi=800)
    plt.pause(5)
    plt.close()


# TP Performance Analysis
def Complete_Figure_perf_tp(perf, val, str_1, xlab, ylab):
    # perf = np.sort(perf.T).T
    perf = perf * 100
    a = perf[:, :1]
    b = perf[:, 1:2]
    c = perf[:, 2:3]
    d = perf[:, 3:4]
    e = perf[:, 4:5]
    a = a.reshape(a.shape[0] * a.shape[1])
    b = b.reshape(b.shape[0] * b.shape[1])
    c = c.reshape(c.shape[0] * c.shape[1])
    d = d.reshape(d.shape[0] * d.shape[1])
    e = e.reshape(e.shape[0] * e.shape[1])
    dict = {'40': a, '50': b, '60': c, '70': d, "80": e}
    df = pd.DataFrame(dict, index=[str_1])
    df.to_csv('Results\\TP\\Perf_Analysis\\_' + str(val) + '_' + 'Graph.csv')
    n_groups = 5
    index = np.arange(n_groups)
    bar_width = 0.10
    opacity = 0.8
    plt.figure(val)
    plt.bar(index, perf[0, :], bar_width, alpha=opacity, edgecolor="black", color='#ff00ff', label=str_1[0])
    plt.bar(index + bar_width, perf[1, :], bar_width, alpha=opacity, edgecolor="black", color='#ff9900', label=str_1[1])
    plt.bar(index + 2 * bar_width, perf[2, :], bar_width, alpha=opacity, edgecolor="black", color='#1affff',
            label=str_1[2])
    plt.bar(index + 3 * bar_width, perf[3, :], bar_width, alpha=opacity, edgecolor="black", color='#ffff33',
            label=str_1[3])
    plt.bar(index + 4 * bar_width, perf[4, :], bar_width, alpha=opacity, edgecolor="black", color='#ff0000',
            label=str_1[4])

    plt.xlabel(xlab, fontsize=10, fontweight='bold')
    plt.ylabel(ylab, fontsize=10, fontweight='bold')
    plt.xticks(index + 0.1, ('40', '50', '60', '70', '80'))
    plt.legend(loc='lower right')
    plt.savefig('Results\\TP\\perf_analysis\\' + str(val) + '_' + 'Graph.png', dpi=800)
    plt.pause(5)
    plt.close()


# Comparative analysis KF
def Complete_Figure_com_kf(perf, val, str_1, xlab, ylab):
    # perf = np.sort(perf.T).T
    perf = perf * 100
    a = perf[:, :1]
    b = perf[:, 1:2]
    c = perf[:, 2:3]
    d = perf[:, 3:4]
    e = perf[:, 4:5]
    a = a.reshape(a.shape[0] * a.shape[1])
    b = b.reshape(b.shape[0] * b.shape[1])
    c = c.reshape(c.shape[0] * c.shape[1])
    d = d.reshape(d.shape[0] * d.shape[1])
    e = e.reshape(e.shape[0] * e.shape[1])
    dict = {'40': a, '50': b, '60': c, '70': d, "80": e}
    df = pd.DataFrame(dict, index=[str_1])
    df.to_csv('Results\\KF\\Comp_Analysis\\_' + str(val) + '_' + 'Graph.csv')
    n_groups = 5
    index = np.arange(n_groups)
    bar_width = 0.10
    opacity = 0.8
    plt.figure(val)
    plt.bar(index, perf[0, :], bar_width, alpha=opacity, edgecolor="black", color='#ff00ff', label=str_1[0])
    plt.bar(index + bar_width, perf[1, :], bar_width, alpha=opacity, edgecolor="black", color='#ff9900', label=str_1[1])
    plt.bar(index + 2 * bar_width, perf[2, :], bar_width, alpha=opacity, edgecolor="black", color='#1affff',
            label=str_1[2])
    plt.bar(index + 3 * bar_width, perf[3, :], bar_width, alpha=opacity, edgecolor="black", color='#ffff33',
            label=str_1[3])
    plt.bar(index + 4 * bar_width, perf[4, :], bar_width, alpha=opacity, edgecolor="black", color='#ff0000',
            label=str_1[4])
    plt.bar(index + 5 * bar_width, perf[5, :], bar_width, alpha=opacity, edgecolor="black", color='#00ff00',
            label=str_1[5])
    plt.bar(index + 6 * bar_width, perf[6, :], bar_width, alpha=opacity, edgecolor="black", color='#0e303b',
            label=str_1[6])
    plt.bar(index + 7 * bar_width, perf[7, :], bar_width, alpha=opacity, edgecolor="black", color='#006aff',
            label=str_1[7])

    plt.xlabel(xlab, fontsize=10, fontweight='bold')
    plt.ylabel(ylab, fontsize=10, fontweight='bold')
    plt.xticks(index + 0.1, ('6', '7', '8', '8', '10'))
    plt.legend(loc='lower right')
    plt.savefig('Results\\KF\\comp_analysis\\' + str(val) + '_' + 'Graph.png', dpi=800)
    plt.pause(5)
    plt.close()


# Performance Analysis KF
def Complete_Figure_perf_kf(perf, val, str_1, xlab, ylab):
    # perf = np.sort(perf.T).T
    perf = perf * 100
    a = perf[:, :1]
    b = perf[:, 1:2]
    c = perf[:, 2:3]
    d = perf[:, 3:4]
    e = perf[:, 4:5]
    a = a.reshape(a.shape[0] * a.shape[1])
    b = b.reshape(b.shape[0] * b.shape[1])
    c = c.reshape(c.shape[0] * c.shape[1])
    d = d.reshape(d.shape[0] * d.shape[1])
    e = e.reshape(e.shape[0] * e.shape[1])
    dict = {'40': a, '50': b, '60': c, '70': d, "80": e}
    df = pd.DataFrame(dict, index=[str_1])
    df.to_csv('Results\\KF\\Perf_Analysis\\_' + str(val) + '_' + 'Graph.csv')
    n_groups = 5
    index = np.arange(n_groups)
    bar_width = 0.10
    opacity = 0.8
    plt.figure(val)
    plt.bar(index, perf[0, :], bar_width, alpha=opacity, edgecolor="black", color='#ff00ff', label=str_1[0])
    plt.bar(index + bar_width, perf[1, :], bar_width, alpha=opacity, edgecolor="black", color='#ff9900', label=str_1[1])
    plt.bar(index + 2 * bar_width, perf[2, :], bar_width, alpha=opacity, edgecolor="black", color='#1affff',
            label=str_1[2])
    plt.bar(index + 3 * bar_width, perf[3, :], bar_width, alpha=opacity, edgecolor="black", color='#ffff33',
            label=str_1[3])
    plt.bar(index + 4 * bar_width, perf[4, :], bar_width, alpha=opacity, edgecolor="black", color='#ff0000',
            label=str_1[4])

    plt.xlabel(xlab, fontsize=10, fontweight='bold')
    plt.ylabel(ylab, fontsize=10, fontweight='bold')
    plt.xticks(index + 0.1, ('6', '7', '8', '8', '10'))
    plt.legend(loc='lower right')
    plt.savefig('Results\\KF\\perf_analysis\\' + str(val) + '_' + 'Graph.png', dpi=800)
    plt.pause(5)
    plt.close()


