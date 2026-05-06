import torch
import joblib
import numpy as np
import os
import torch.nn as nn

# -------------------------------
# PATH
# -------------------------------

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# -------------------------------
# MODEL (same as training)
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
# SPECIES k DATA (IMPORTANT)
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
# LOAD MODEL + SCALER
# -------------------------------

def load_species_model(species):

    model_path = os.path.join(base_dir, "model", f"{species}_model.pth")
    scaler_path = os.path.join(base_dir, "model", f"{species}_scaler.pkl")
    target_scaler_path = os.path.join(base_dir, "model", f"{species}_target_scaler.pkl")

    if not os.path.exists(model_path):
        raise ValueError(f"Model not found for {species}")

    if not os.path.exists(scaler_path):
        raise ValueError(f"Scaler not found for {species}")

    if not os.path.exists(target_scaler_path):
        raise ValueError(f"Target scaler not found for {species}")

    model = LSTMModel()
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    scaler = joblib.load(scaler_path)
    target_scaler = joblib.load(target_scaler_path)

    return model, scaler, target_scaler

# -------------------------------
# k INTERPOLATION
# -------------------------------

def get_k_values(T_seq, species):

    species_table = species_k_data[species]

    temps = np.array(list(species_table.keys()))
    k_vals = np.array(list(species_table.values()))

    return np.interp(T_seq, temps, k_vals)

# -------------------------------
# MAIN PREDICTION FUNCTION
# -------------------------------

def predict_rul(species, temp_seq, rh_seq, max_sequence_length=120):

    model, scaler, target_scaler = load_species_model(species)

    temp_seq = np.array(temp_seq)
    rh_seq = np.array(rh_seq)

    if len(temp_seq) < 5:
        raise ValueError("Sequence too short")

    # keep last N values
    temp_seq = temp_seq[-max_sequence_length:]
    rh_seq = rh_seq[-max_sequence_length:]

    # convert units
    T = temp_seq + 273
    RH = rh_seq / 100

    # correct k values
    k_seq = get_k_values(T, species)

    # features
    features = np.stack([T, RH, k_seq], axis=1)

    # padding
    padded = np.zeros((max_sequence_length, 3))
    padded[:len(features)] = features

    # scaling
    features_scaled = scaler.transform(padded)

    features_scaled = features_scaled.reshape(1, max_sequence_length, 3)

    x = torch.tensor(features_scaled, dtype=torch.float32)
    lengths = torch.tensor([len(features)], dtype=torch.long)

    with torch.no_grad():
        pred_scaled = model(x, lengths).numpy()

    rul = target_scaler.inverse_transform(pred_scaled).item()

    return max(rul, 0)

# -------------------------------
# TEST BLOCK
# -------------------------------

if __name__ == "__main__":

    temp_seq = [30, 32, 33, 31, 29] * 25
    rh_seq = [60, 55, 50, 65, 70] * 25

    result = predict_rul("potato", temp_seq, rh_seq)

    print("Predicted RUL:", result)
