# import pandas as pd
# import os
# import numpy as np
# base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# os.makedirs(os.path.join(base_dir, "model"), exist_ok=True)

# data_path = os.path.join(base_dir, "dataset", "testset.csv")

# df = pd.read_csv(data_path)
# df = df.drop([ ' _conds', ' _dewptm', ' _fog', ' _hail',
#        ' _heatindexm',  ' _precipm', ' _pressurem', ' _rain', ' _snow',
#   ' _thunder', ' _tornado', ' _vism', ' _wdird', ' _wdire',
#        ' _wgustm', ' _windchillm', ' _wspdm'], axis=1)

# df.rename(columns={" _tempm": "temp_C", " _hum": "humidity"}, inplace=True)
# df["datetime"] = pd.to_datetime(df["datetime_utc"], format="%Y%m%d-%H:%M")

# # drop missing
# df = df.dropna()

# df["T"] = df["temp_C"] + 273  
# df["RH"] = df["humidity"] / 100 

# df = df.sort_values("datetime")
# df.reset_index(drop=True, inplace=True)

# C0 = 1.0
# A = 0.001
# Ea = 50000
# R = 8.314
# B = 1.2
# dt = 1 
# def simulate_degradation(temp_series, rh_series):
#     C = C0
#     history = []
    
#     for i in range(len(temp_series)):
#         T = temp_series[i]
#         RH = rh_series[i]
        
#         rate = A * np.exp(-(Ea/(R*T)) + B*RH)
#         C -= rate * dt
        
#         history.append(C)
        
#         if C <= 0.2:  # spoilage threshold
#             return history, i  # spoilage time
    
#     return history, len(temp_series)

# sequence_length = 48   # 48 hours

# X = []
# y = []

# for start in range(0, len(df) - sequence_length - 50, 10):
    
#     temp_seq = df["T"].values[start:start+200]
#     rh_seq   = df["RH"].values[start:start+200]
    
#     # simulate degradation
#     C_hist, spoil_time = simulate_degradation(temp_seq, rh_seq)
    
#     if spoil_time <= sequence_length:
#         continue
    
#     # choose observation point
#     t_obs = sequence_length
    
#     # remaining life
#     RUL = spoil_time - t_obs
    
#     # input sequence
#     seq_T = temp_seq[:sequence_length]
#     seq_RH = rh_seq[:sequence_length]
    
#     # optional features
#     features = np.stack([seq_T, seq_RH], axis=1)
    
#     X.append(features)
#     y.append(RUL)

# X = np.array(X)
# y = np.array(y)


# from sklearn.preprocessing import MinMaxScaler

# scaler = MinMaxScaler()

# X_reshaped = X.reshape(-1, X.shape[-1])
# X_scaled = scaler.fit_transform(X_reshaped)

# X = X_scaled.reshape(X.shape)

# import joblib

# scaler_path = os.path.join(base_dir, "model", "scaler.pkl")

# joblib.dump(scaler, scaler_path)
# from sklearn.model_selection import train_test_split

# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)


# import torch

# X_train = torch.tensor(X_train, dtype=torch.float32)
# y_train = torch.tensor(y_train, dtype=torch.float32)

# X_test = torch.tensor(X_test, dtype=torch.float32)
# y_test = torch.tensor(y_test, dtype=torch.float32)


# import torch.nn as nn

# class LSTMModel(nn.Module):
#     def __init__(self, input_size, hidden_size):
#         super(LSTMModel, self).__init__()
        
#         self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
#         self.fc = nn.Linear(hidden_size, 1)
    
#     def forward(self, x):
#         out, _ = self.lstm(x)               # (batch, time, hidden)
#         out = out[:, -1, :]                 # take last timestep
#         out = self.fc(out)                  # output layer
#         return out
    
    
# input_size = X_train.shape[2]   # features (T, RH, etc.)
# hidden_size = 64

# model = LSTMModel(input_size, hidden_size)

# import torch
# criterion = nn.MSELoss()
# optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
# epochs = 20
# batch_size = 32

# for epoch in range(epochs):
    
#     for i in range(0, len(X_train), batch_size):
        
#         X_batch = X_train[i:i+batch_size]
#         y_batch = y_train[i:i+batch_size].unsqueeze(1)
        
#         # Forward pass
#         outputs = model(X_batch)
#         loss = criterion(outputs, y_batch)
        
#         # Backpropagation
#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()
    
#     print(f"Epoch {epoch+1}, Loss: {loss.item()}")
    
    
    
    
# model_path = os.path.join(base_dir, "model", "lstm_model.pth")

# torch.save(model.state_dict(), model_path)

# print("Model saved successfully")
# model.eval()

# with torch.no_grad():
#     predictions = model(X_test)

# predictions = predictions.detach().numpy()
# y_true = y_test.detach().numpy()
# model.load_state_dict(torch.load(model_path))

# from sklearn.metrics import r2_score

# r2 = r2_score(y_true, predictions)
# print("R2:", r2)

# temp_seq = df['temp_C'].iloc[900:1096].values
# rh_seq = df['humidity'].iloc[900:1096].values

# def predict_rul(model, scaler, temp_seq, rh_seq, sequence_length=48):
#     """
#     Predict Remaining Useful Life (RUL) from temperature & humidity sequence
    
#     Parameters:
#     - model: trained PyTorch model
#     - scaler: fitted scaler used during training
#     - temp_seq: list/array of temperatures in °C
#     - rh_seq: list/array of humidity in %
#     - sequence_length: length used during training
    
#     Returns:
#     - RUL (hours)
#     """
    
#     import numpy as np
#     import torch
    
#     # Step 1: Check input length
#     if len(temp_seq) < sequence_length or len(rh_seq) < sequence_length:
#         raise ValueError(f"Input sequence must be at least {sequence_length} long")
    
#     # Step 2: Take last sequence_length values
#     temp_seq = np.array(temp_seq[-sequence_length:])
#     rh_seq = np.array(rh_seq[-sequence_length:])
    
#     # Step 3: Convert units
#     T = temp_seq + 273            # Celsius → Kelvin
#     RH = rh_seq / 100             # % → fraction
    
#     # Step 4: Create feature matrix
#     features = np.stack([T, RH], axis=1)   # shape (seq_len, 2)
    
#     # Step 5: Scale using same scaler
#     features_scaled = scaler.transform(features)
    
#     # Step 6: Reshape for LSTM
#     features_scaled = features_scaled.reshape(1, sequence_length, 2)
    
#     # Step 7: Convert to tensor
#     input_tensor = torch.tensor(features_scaled, dtype=torch.float32)
    
#     # Step 8: Predict
#     model.eval()
#     with torch.no_grad():
#         prediction = model(input_tensor)
    
#     RUL = prediction.item()
    
#     return RUL
    
    
# import joblib

# scaler = joblib.load(scaler_path)

# rul = predict_rul(model, scaler, temp_seq, rh_seq, 196)

# print(f"\nPredicted Remaining Shelf Life: {rul:.2f} hours")

# import pandas as pd
# import os
# import numpy as np
# import torch
# import torch.nn as nn
# import joblib

# from sklearn.preprocessing import MinMaxScaler
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import r2_score

# # -------------------------------
# # PATHS
# # -------------------------------

# base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# os.makedirs(os.path.join(base_dir, "model"), exist_ok=True)

# data_path = os.path.join(base_dir, "dataset", "testset.csv")

# model_path = os.path.join(base_dir, "model", "lstm_model.pth")

# scaler_path = os.path.join(base_dir, "model", "scaler.pkl")

# # -------------------------------
# # LOAD DATA
# # -------------------------------

# df = pd.read_csv(data_path)

# df = df.drop([
#     ' _conds', ' _dewptm', ' _fog', ' _hail',
#     ' _heatindexm', ' _precipm', ' _pressurem',
#     ' _rain', ' _snow', ' _thunder', ' _tornado',
#     ' _vism', ' _wdird', ' _wdire',
#     ' _wgustm', ' _windchillm', ' _wspdm'
# ], axis=1)

# df.rename(columns={
#     " _tempm": "temp_C",
#     " _hum": "humidity"
# }, inplace=True)

# df["datetime"] = pd.to_datetime(
#     df["datetime_utc"],
#     format="%Y%m%d-%H:%M"
# )

# df = df.dropna()

# df["T"] = df["temp_C"] + 273
# df["RH"] = df["humidity"] / 100

# df = df.sort_values("datetime")

# df.reset_index(drop=True, inplace=True)

# print(df.head())

# # -------------------------------
# # PHYSICS CONSTANTS
# # -------------------------------

# C0 = 1.0
# A = 0.001
# Ea = 50000
# R = 8.314
# B = 1.2
# dt = 1

# # -------------------------------
# # DEGRADATION MODEL
# # -------------------------------

# def simulate_degradation(temp_series, rh_series):

#     C = C0
#     history = []

#     for i in range(len(temp_series)):

#         T = temp_series[i]
#         RH = rh_series[i]

#         rate = A * np.exp(-(Ea / (R * T)) + B * RH)

#         C -= rate * dt

#         history.append(C)

#         if C <= 0.2:
#             return history, i

#     return history, len(temp_series)

# # -------------------------------
# # DATASET GENERATION
# # -------------------------------

# X = []
# y = []

# max_sequence_length = 120 

# for start in range(0, len(df) - max_sequence_length - 50, 25):

#     temp_seq = df["T"].values[start:start + max_sequence_length]

#     rh_seq = df["RH"].values[start:start + max_sequence_length]

#     # simulate degradation
#     C_hist, spoil_time = simulate_degradation(
#         temp_seq,
#         rh_seq
#     )

#     # generate progressive sequences
#     for seq_len in range(5, min(spoil_time, max_sequence_length),10):

#         seq_T = temp_seq[:seq_len]

#         seq_RH = rh_seq[:seq_len]

#         # physics feature
#         k_seq = A * np.exp(
#             -(Ea / (R * seq_T)) + B * seq_RH
#         )

#         features = np.stack(
#             [seq_T, seq_RH, k_seq],
#             axis=1
#         )

#         # padding
#         padded = np.zeros((max_sequence_length, 3))

#         padded[:seq_len] = features

#         # Remaining Useful Life
#         RUL = spoil_time - seq_len

#         X.append(padded)

#         y.append(RUL)

# X = np.array(X)

# y = np.array(y)

# print("\nDataset Shape")
# print(X.shape)
# print(y.shape)

# # -------------------------------
# # NORMALIZATION
# # -------------------------------

# scaler = MinMaxScaler()

# X_reshaped = X.reshape(-1, X.shape[-1])

# X_scaled = scaler.fit_transform(X_reshaped)

# X = X_scaled.reshape(X.shape)

# joblib.dump(scaler, scaler_path)

# print("\nScaler saved")

# # -------------------------------
# # TRAIN TEST SPLIT
# # -------------------------------

# X_train, X_test, y_train, y_test = train_test_split(
#     X,
#     y,
#     test_size=0.2
# )

# # -------------------------------
# # CONVERT TO TENSORS
# # -------------------------------

# X_train = torch.tensor(X_train, dtype=torch.float32)

# y_train = torch.tensor(y_train, dtype=torch.float32)

# X_test = torch.tensor(X_test, dtype=torch.float32)

# y_test = torch.tensor(y_test, dtype=torch.float32)

# # -------------------------------
# # LSTM MODEL
# # -------------------------------

# class LSTMModel(nn.Module):

#     def __init__(self, input_size, hidden_size):

#         super(LSTMModel, self).__init__()

#         self.lstm = nn.LSTM(
#             input_size,
#             hidden_size,
#             batch_first=True
#         )

#         self.fc = nn.Linear(hidden_size, 1)

#     def forward(self, x):

#         out, _ = self.lstm(x)

#         out = out[:, -1, :]

#         out = self.fc(out)

#         return out

# # -------------------------------
# # MODEL INIT
# # -------------------------------

# input_size = X_train.shape[2]

# hidden_size = 64

# model = LSTMModel(
#     input_size,
#     hidden_size
# )

# criterion = nn.MSELoss()

# optimizer = torch.optim.Adam(
#     model.parameters(),
#     lr=0.001
# )

# # -------------------------------
# # TRAINING
# # -------------------------------

# epochs = 20

# batch_size = 32

# print("\nTraining Started\n")

# for epoch in range(epochs):

#     for i in range(0, len(X_train), batch_size):

#         X_batch = X_train[i:i + batch_size]

#         y_batch = y_train[i:i + batch_size].unsqueeze(1)

#         outputs = model(X_batch)

#         loss = criterion(outputs, y_batch)

#         optimizer.zero_grad()

#         loss.backward()

#         optimizer.step()

#     print(f"Epoch {epoch+1}, Loss: {loss.item()}")

# # -------------------------------
# # SAVE MODEL
# # -------------------------------

# torch.save(
#     model.state_dict(),
#     model_path
# )

# print("\nModel saved successfully")

# # -------------------------------
# # EVALUATION
# # -------------------------------

# model.eval()

# with torch.no_grad():

#     predictions = model(X_test)

# predictions = predictions.detach().numpy()

# y_true = y_test.detach().numpy()

# r2 = r2_score(y_true, predictions)

# print("\nR2 Score:", r2)

# # -------------------------------
# # PREDICTION FUNCTION
# # -------------------------------

# def predict_rul(
#     model,
#     scaler,
#     temp_seq,
#     rh_seq,
#     max_sequence_length=120
# ):

#     if len(temp_seq) < 5:
#         raise ValueError(
#             "Input sequence too short"
#         )

#     temp_seq = np.array(temp_seq)

#     rh_seq = np.array(rh_seq)

#     # keep latest sequence
#     temp_seq = temp_seq[-max_sequence_length:]

#     rh_seq = rh_seq[-max_sequence_length:]

#     # unit conversion
#     T = temp_seq + 273

#     RH = rh_seq / 100

#     # physics feature
#     k_seq = A * np.exp(
#         -(Ea / (R * T)) + B * RH
#     )

#     features = np.stack(
#         [T, RH, k_seq],
#         axis=1
#     )

#     # padding
#     padded = np.zeros((max_sequence_length, 3))

#     padded[:len(features)] = features

#     # scaling
#     features_scaled = scaler.transform(padded)

#     # reshape
#     features_scaled = features_scaled.reshape(
#         1,
#         max_sequence_length,
#         3
#     )

#     input_tensor = torch.tensor(
#         features_scaled,
#         dtype=torch.float32
#     )

#     model.eval()

#     with torch.no_grad():

#         prediction = model(input_tensor)

#     RUL = prediction.item()

#     RUL = max(RUL, 0)

#     return RUL

# # -------------------------------
# # TEST PREDICTION
# # -------------------------------

# temp_seq = df['temp_C'].iloc[900:1096].values

# rh_seq = df['humidity'].iloc[900:1096].values

# scaler = joblib.load(scaler_path)

# rul = predict_rul(
#     model,
#     scaler,
#     temp_seq,
#     rh_seq
# )

# print(f"\nPredicted Remaining Shelf Life: {rul:.2f} hours")


# import pandas as pd
# import os
# import numpy as np
# import torch
# import torch.nn as nn
# import joblib

# from sklearn.preprocessing import MinMaxScaler
# from sklearn.model_selection import train_test_split

# # -------------------------------
# # PATHS
# # -------------------------------

# base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# os.makedirs(os.path.join(base_dir, "model"), exist_ok=True)

# data_path = os.path.join(base_dir, "dataset", "testset.csv")

# # -------------------------------
# # LOAD DATA
# # -------------------------------

# df = pd.read_csv(data_path)

# df = df.drop([
#     ' _conds', ' _dewptm', ' _fog', ' _hail',
#     ' _heatindexm', ' _precipm', ' _pressurem',
#     ' _rain', ' _snow', ' _thunder', ' _tornado',
#     ' _vism', ' _wdird', ' _wdire',
#     ' _wgustm', ' _windchillm', ' _wspdm'
# ], axis=1)

# df.rename(columns={
#     " _tempm": "temp_C",
#     " _hum": "humidity"
# }, inplace=True)

# df["datetime"] = pd.to_datetime(df["datetime_utc"], format="%Y%m%d-%H:%M")

# df = df.dropna()

# df["T"] = df["temp_C"] + 273
# df["RH"] = df["humidity"] / 100

# df = df.sort_values("datetime")
# df.reset_index(drop=True, inplace=True)

# # -------------------------------
# # USER INPUT DATA (EDIT THIS)
# # -------------------------------

# species_k_data = {
#     "tomato": {
#         288: 0.002,
#         298: 0.005,
#         308: 0.01,
#         318: 0.02
#     },
#     "banana": {
#         288: 0.0015,
#         298: 0.004,
#         308: 0.009,
#         318: 0.018
#     }
# }

# # -------------------------------
# # CONSTANTS
# # -------------------------------

# C0 = 1.0
# B = 1.2
# dt = 1

# max_sequence_length = 120

# # -------------------------------
# # MODEL
# # -------------------------------

# class LSTMModel(nn.Module):
#     def __init__(self, input_size, hidden_size=64, num_layers=2):
#         super(LSTMModel, self).__init__()
        
#         self.lstm = nn.LSTM(
#             input_size,
#             hidden_size,
#             num_layers=num_layers,
#             batch_first=True,
#             dropout=0.2
#         )
        
#         self.fc1 = nn.Linear(hidden_size, 32)
#         self.relu = nn.ReLU()
#         self.fc2 = nn.Linear(32, 1)

#     def forward(self, x):
#         out, _ = self.lstm(x)
        
#         out = out[:, -1, :]   # last timestep
        
#         out = self.fc1(out)
#         out = self.relu(out)
#         out = self.fc2(out)
        
#         return out

# # -------------------------------
# # TRAIN FOR EACH SPECIES
# # -------------------------------

# for species_name, species_table in species_k_data.items():

#     print(f"\nTraining for {species_name}\n")

#     def get_k(T_seq):
#         return np.interp(
#             T_seq,
#             list(species_table.keys()),
#             list(species_table.values())
#         )

#     def simulate_degradation(temp_series, rh_series):
#         C = C0
#         for i in range(len(temp_series)):
#             T = temp_series[i]
#             RH = rh_series[i]

#             k_val = np.interp(
#                 T,
#                 list(species_table.keys()),
#                 list(species_table.values())
#             )

#             rate = k_val * np.exp(B * RH)

#             C -= rate * dt

#             if C <= 0.2:
#                 return i

#         return len(temp_series)

#     X = []
#     y = []

#     for start in range(0, len(df) - max_sequence_length - 50, 25):

#         temp_seq = df["T"].values[start:start + max_sequence_length]
#         rh_seq = df["RH"].values[start:start + max_sequence_length]

#         spoil_time = simulate_degradation(temp_seq, rh_seq)

#         for seq_len in range(5, min(spoil_time, max_sequence_length), 10):

#             seq_T = temp_seq[:seq_len]
#             seq_RH = rh_seq[:seq_len]

#             k_seq = get_k(seq_T)

#             features = np.stack([seq_T, seq_RH, k_seq], axis=1)

#             padded = np.zeros((max_sequence_length, 3))
#             padded[:seq_len] = features

#             RUL = spoil_time - seq_len

#             X.append(padded)
#             y.append(RUL)

#     X = np.array(X)
#     y = np.array(y)

#     print("Dataset:", X.shape)

#     # -------------------------------
#     # NORMALIZATION
#     # -------------------------------

#     scaler = MinMaxScaler()

#     X_reshaped = X.reshape(-1, X.shape[-1])
#     X_scaled = scaler.fit_transform(X_reshaped)
#     X = X_scaled.reshape(X.shape)

#     scaler_path = os.path.join(base_dir, "model", f"{species_name}_scaler.pkl")
#     joblib.dump(scaler, scaler_path)

#     # -------------------------------
#     # TRAIN TEST SPLIT
#     # -------------------------------

#     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

#     X_train = torch.tensor(X_train, dtype=torch.float32)
#     y_train = torch.tensor(y_train, dtype=torch.float32)

#     # -------------------------------
#     # TRAINING
#     # -------------------------------

#     model = LSTMModel(3, 64)

#     optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
#     criterion = nn.MSELoss()

#     for epoch in range(10):
#         for i in range(0, len(X_train), 32):
#             X_batch = X_train[i:i+32]
#             y_batch = y_train[i:i+32].unsqueeze(1)

#             out = model(X_batch)
#             loss = criterion(out, y_batch)

#             optimizer.zero_grad()
#             loss.backward()
#             optimizer.step()

#         print(f"{species_name} Epoch {epoch+1}, Loss: {loss.item()}")

#     model_path = os.path.join(base_dir, "model", f"{species_name}_model.pth")
#     torch.save(model.state_dict(), model_path)

#     print(f"{species_name} model saved")


import pandas as pd
import os
import numpy as np
import torch
import torch.nn as nn
import joblib
import random

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

# -------------------------------
# PATHS
# -------------------------------

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

os.makedirs(os.path.join(base_dir, "model"), exist_ok=True)

data_path = os.path.join(base_dir, "dataset", "testset.csv")

# -------------------------------
# LOAD DATA
# -------------------------------

df = pd.read_csv(data_path)

df = df.drop([
    ' _conds', ' _dewptm', ' _fog', ' _hail',
    ' _heatindexm', ' _precipm', ' _pressurem',
    ' _rain', ' _snow', ' _thunder', ' _tornado',
    ' _vism', ' _wdird', ' _wdire',
    ' _wgustm', ' _windchillm', ' _wspdm'
], axis=1)

df.rename(columns={
    " _tempm": "temp_C",
    " _hum": "humidity"
}, inplace=True)

df["datetime"] = pd.to_datetime(df["datetime_utc"], format="%Y%m%d-%H:%M")

df = df.dropna()

df["T"] = df["temp_C"] + 273
df["RH"] = df["humidity"] / 100

df = df.sort_values("datetime")
df.reset_index(drop=True, inplace=True)

# -------------------------------
# REAL k DATA (FROM YOUR TABLE)
# -------------------------------

species_k_data = {

    "potato": {
        277: 1/(120*24),
        283: 1/(75*24),
        293: 1/(10*24),
        303: 1/(4*24),
    },

    "onion": {
        273: 1/(90*24),
        283: 1/(45*24),
        293: 1/(21*24),
        303: 1/(8*24),
    },

    "apple": {
        273: 1/(120*24),
        283: 1/(45*24),
        293: 1/(10*24),
        303: 1/(4*24),
    },

    "banana": {
        277: 1/(1.5*24),
        287: 1/(10*24),
        293: 1/(3.5*24),
        303: 1/(1.5*24),
    },

    "mango": {
        278: 1/(2.5*24),
        285: 1/(17.5*24),
        293: 1/(6*24),
        303: 1/(2.5*24),
    },

    "carrot": {
        273: 1/(60*24),
        283: 1/(17.5*24),
        293: 1/(4*24),
        303: 1/(1.5*24),
    },

    "cucumber": {
        277: 1/(2.5*24),
        285: 1/(12*24),
        293: 1/(4*24),
        303: 1/(1.5*24),
    },

    "spinach": {
        273: 1/(12*24),
        283: 1/(5*24),
        293: 1/(1.5*24),
        303: 1/(18),
    },

    "bell_pepper": {
        277: 1/(4*24),
        283: 1/(17.5*24),
        293: 1/(6*24),
        303: 1/(1.5*24),
    },

    "tomato": {
        278: 1/(17.5*24),
        283: 1/(17.5*24),
        293: 1/(8.5*24),
        303: 1/(2*24),
    },

    "wheat": {
        278: 1/(4*365*24),
        293: 1/(1.5*365*24),
        303: 1/(7.5*30*24),
        308: 1/(4.5*30*24),
    },

    "rice": {
        278: 1/(3.5*365*24),
        293: 1/(1.5*365*24),
        303: 1/(9*30*24),
        308: 1/(4.5*30*24),
    },

    "maize": {
        278: 1/(2.5*365*24),
        293: 1/(1.5*365*24),
        303: 1/(6*30*24),
        308: 1/(2*30*24),
    },

    "sugarcane": {
        277: 1/(18*24),
        288: 1/(10*24),
        298: 1/(4*24),
        308: 1/(1.5*24),
    }
}

# -------------------------------
# CONSTANTS
# -------------------------------

C0 = 1.0
B = 1.2
dt = 1

max_sequence_length = 120
batch_size = 32
epochs = int(os.getenv("EPOCHS", "20"))
selected_species = os.getenv("TRAIN_SPECIES")

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# -------------------------------
# MODEL
# -------------------------------

class LSTMModel(nn.Module):
    def __init__(self, input_size=3, hidden_size=64, num_layers=2):
        super(LSTMModel, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2
        )
        
        self.fc1 = nn.Linear(hidden_size, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x, lengths=None):
        out, _ = self.lstm(x)

        if lengths is None:
            lengths = (x.abs().sum(dim=2) > 0).sum(dim=1)

        lengths = lengths.clamp(min=1).to(out.device)
        last_indices = (lengths - 1).view(-1, 1, 1).expand(-1, 1, out.size(2))
        out = out.gather(1, last_indices).squeeze(1)

        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        return out

# -------------------------------
# TRAIN FOR EACH SPECIES
# -------------------------------

for species_name, species_table in species_k_data.items():
    if selected_species and species_name != selected_species:
        continue

    print(f"\nTraining for {species_name}\n", flush=True)

    def get_k(T_seq):
        return np.interp(
            T_seq,
            list(species_table.keys()),
            list(species_table.values())
        )

    def simulate_degradation(temp_series, rh_series):
        C = C0
        for i in range(len(temp_series)):
            T = temp_series[i]
            RH = rh_series[i]

            k_val = np.interp(
                T,
                list(species_table.keys()),
                list(species_table.values())
            )

            rate = k_val * np.exp(B * RH)

            C -= rate * dt

            if C <= 0.2:
                return i

        return len(temp_series)

    X = []
    y = []
    sequence_lengths = []

    for start in range(0, len(df) - max_sequence_length - 50, 50):

        temp_seq = df["T"].values[start:start + max_sequence_length]
        rh_seq = df["RH"].values[start:start + max_sequence_length]

        spoil_time = simulate_degradation(temp_seq, rh_seq)

        for seq_len in range(10, min(spoil_time, max_sequence_length), 15):

            seq_T = temp_seq[:seq_len]
            seq_RH = rh_seq[:seq_len]

            k_seq = get_k(seq_T)

            features = np.stack([seq_T, seq_RH, k_seq], axis=1)

            padded = np.zeros((max_sequence_length, 3))
            padded[:seq_len] = features

            RUL = spoil_time - seq_len

            X.append(padded)
            y.append(RUL)
            sequence_lengths.append(seq_len)

    X = np.array(X)
    y = np.array(y)
    sequence_lengths = np.array(sequence_lengths)

    print("Dataset:", X.shape, flush=True)

    # -------------------------------
    # NORMALIZATION
    # -------------------------------

    scaler = MinMaxScaler()

    X_reshaped = X.reshape(-1, X.shape[-1])
    X_scaled = scaler.fit_transform(X_reshaped)
    X = X_scaled.reshape(X.shape)

    scaler_path = os.path.join(base_dir, "model", f"{species_name}_scaler.pkl")
    joblib.dump(scaler, scaler_path)

    y_scaler = MinMaxScaler()
    y_scaled = y_scaler.fit_transform(y.reshape(-1, 1)).reshape(-1)

    y_scaler_path = os.path.join(base_dir, "model", f"{species_name}_target_scaler.pkl")
    joblib.dump(y_scaler, y_scaler_path)

    # -------------------------------
    # TRAIN TEST SPLIT
    # -------------------------------

    X_train, X_test, y_train, y_test, len_train, len_test, y_raw_train, y_raw_test = train_test_split(
        X,
        y_scaled,
        sequence_lengths,
        y,
        test_size=0.2,
        random_state=42,
        shuffle=True
    )

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)
    len_train = torch.tensor(len_train, dtype=torch.long)

    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.float32)
    len_test = torch.tensor(len_test, dtype=torch.long)

    # -------------------------------
    # TRAINING
    # -------------------------------

    model = LSTMModel()

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.SmoothL1Loss()

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        batches = 0

        permutation = torch.randperm(len(X_train))

        for i in range(0, len(X_train), batch_size):
            batch_indices = permutation[i:i + batch_size]
            X_batch = X_train[batch_indices]
            y_batch = y_train[batch_indices].unsqueeze(1)
            len_batch = len_train[batch_indices]

            out = model(X_batch, len_batch)
            loss = criterion(out, y_batch)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            batches += 1

        model.eval()
        with torch.no_grad():
            test_pred_scaled = model(X_test, len_test).detach().numpy()
            test_pred = y_scaler.inverse_transform(test_pred_scaled).reshape(-1)
            test_rmse = np.sqrt(np.mean((test_pred - y_raw_test) ** 2))

        avg_loss = epoch_loss / batches
        print(f"{species_name} Epoch {epoch+1}, Loss: {avg_loss:.6f}, Val RMSE: {test_rmse:.2f}", flush=True)

    model_path = os.path.join(base_dir, "model", f"{species_name}_model.pth")
    torch.save(model.state_dict(), model_path)

    print(f"{species_name} model saved", flush=True)
