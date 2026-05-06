# Crop Shelf Life Prediction System

A physics-informed machine learning project that predicts the remaining shelf life of agricultural crops using crop-specific degradation data, temperature, humidity, real-time weather data, harvest time, and an LSTM time-series model.

The system is designed for farmers, vendors, and supply-chain users who need a simple answer to a very practical question:

> How long will this crop remain usable under the current and upcoming weather conditions?

---

## 1. Problem Statement

A large portion of agricultural produce in rural and low-income areas gets wasted because of:

- Lack of cold storage
- Poor logistics
- Unpredictable weather conditions
- Limited scientific tools for estimating spoilage
- Delay between harvesting, transport, sale, and consumption

Farmers often do not know:

> How long will my crop stay fresh in the current conditions?

This uncertainty leads to:

- Financial losses for farmers
- Food wastage
- Inefficient supply chains
- Poor inventory decisions by vendors
- Reduced food availability for consumers

This project tries to solve that gap by combining heat transfer concepts, degradation physics, real weather data, and machine learning.

---

## 2. Objective

The goal of this project is to build a technology-based shelf-life prediction system that can:

- Predict the remaining useful life of crops
- Use real-time and forecast weather data
- Adapt to different crop types
- Use crop-specific spoilage behavior
- Consider harvest date and harvest time
- Help farmers understand spoilage risk
- Support regional languages for rural usability
- Allow location selection through text or an India map

The final output is the estimated time remaining before spoilage, shown in hours, along with a risk category.

---

## 3. Core Idea

The core idea is to combine:

- Heat transfer principles
- Temperature-dependent degradation physics
- Humidity effects
- Crop-specific empirical shelf-life data
- Time-series machine learning using LSTM
- Real-time weather and forecast weather

Together, these are used to predict:

> Remaining Useful Life, or RUL, of crops.

The project is not only a machine learning model. It is a physics-informed machine learning system where the ML model receives physically meaningful features.

---

## 4. Engineering Concept: Heat Transfer and Degradation

Crop spoilage depends strongly on environmental conditions. Temperature is especially important because many biochemical and microbial degradation processes accelerate at higher temperatures.

In heat transfer and chemical kinetics, temperature affects reaction rates. As temperature increases, reaction rates generally increase, which means spoilage becomes faster.

This project uses the idea:

```text
Higher temperature -> faster degradation -> shorter shelf life
```

Humidity is also included because high moisture conditions can accelerate microbial growth, softening, and spoilage.

The degradation rate used in the simulation is:

```text
rate = k(T) * exp(B * RH)
```

Where:

- `k(T)` is the crop-specific temperature-dependent degradation constant
- `RH` is relative humidity as a fraction between 0 and 1
- `B` is a humidity sensitivity constant
- `exp(B * RH)` increases the spoilage rate at higher humidity

The crop quality variable is updated as:

```text
C = C - rate * dt
```

Where:

- `C` is the remaining quality index
- Initial quality `C0 = 1.0`
- Spoilage threshold is `C <= 0.2`
- `dt = 1 hour`

When `C` falls below the threshold, the crop is considered spoiled.

---

## 5. Arrhenius-Type Degradation Concept

The project is based on the concept that temperature affects degradation rate. Instead of fitting a full Arrhenius equation from laboratory data, this implementation uses empirical crop shelf-life values and converts them into degradation constants.

For each crop:

```text
k = 1 / shelf_life_in_hours
```

This gives a practical degradation constant at specific temperatures.

For temperatures between known values, the code uses interpolation:

```python
np.interp(T, known_temperatures, known_k_values)
```

This allows the model to estimate `k` for any hourly temperature in the weather sequence.

---

## 6. Crop Data and k-Value Modeling

The project includes crop-specific shelf-life behavior for fruits, vegetables, and grains.

Supported crops:

| Category | Crops |
|---|---|
| Fruits | Apple, Banana, Mango |
| Vegetables | Potato, Onion, Tomato, Carrot, Cucumber, Spinach, Bell Pepper |
| Grains and other crops | Wheat, Rice, Maize, Sugarcane |

Total supported crops: 14

For each crop, the code stores a temperature table. Each temperature maps to a shelf-life estimate, which is converted into:

```text
k = 1 / shelf life in hours
```

Example for potato:

```python
"potato": {
    277: 1/(120*24),
    283: 1/(75*24),
    293: 1/(10*24),
    303: 1/(4*24),
}
```

This means potato has a longer shelf life at lower temperatures and a shorter shelf life at higher temperatures.

---

## 7. Dataset

The project uses:

```text
dataset/testset.csv
```

The dataset contains historical weather information, including:

- Timestamp
- Temperature
- Humidity
- Other weather columns

During training, unnecessary columns are removed. The useful columns are renamed:

```python
" _tempm" -> "temp_C"
" _hum"   -> "humidity"
```

Then the data is converted into model-ready physical variables:

```python
T = temp_C + 273
RH = humidity / 100
```

Where:

- `T` is temperature in Kelvin
- `RH` is relative humidity fraction

---

## 8. Data Generation Pipeline

The model does not directly train on raw weather rows only. It creates time-series samples through a physics-based degradation simulation.

For each crop:

1. Load historical weather data
2. Extract temperature and humidity sequences
3. Estimate crop-specific `k(T)` values
4. Simulate degradation over time
5. Find spoilage time
6. Generate partial observation sequences
7. Calculate remaining useful life:

```text
RUL = spoil_time - observed_sequence_length
```

Each training sample has:

```text
Input X: [Temperature, Humidity, k]
Target y: Remaining Useful Life
```

The maximum sequence length is:

```text
120 hours
```

Shorter sequences are padded with zeros.

---

## 9. System Pipeline

The full system works like this:

```text
Farmer input
Crop + location + harvest date + harvest time
        |
        v
WeatherAPI
Past/current weather + future forecast weather
        |
        v
Time-series generation
Temperature + humidity sequence
        |
        v
Crop-specific k interpolation
Temperature -> k(T)
        |
        v
LSTM model
Learns temporal degradation behavior
        |
        v
Shelf-life prediction
Remaining useful life in hours
        |
        v
Risk classification
Safe / Moderate / High risk
```

---

## 10. Machine Learning Model

The project uses a deep learning model based on LSTM.

LSTM stands for Long Short-Term Memory. It is suitable here because crop spoilage depends on a sequence of environmental conditions, not only one temperature value.

Why LSTM?

- Handles time-series data
- Captures temporal degradation trends
- Learns non-linear behavior
- Can use varying sequence lengths
- Works with hourly weather data

Model input:

```text
[Temperature, Humidity, k]
```

Model architecture:

```text
Input: 3 features per timestep
        |
        v
2-layer LSTM
Hidden size: 64
Dropout: 0.2
        |
        v
Dense layer: 64 -> 32
ReLU activation
        |
        v
Dense layer: 32 -> 1
        |
        v
Output: Remaining shelf life
```

The model is implemented in:

```text
model/training.py
model/interface.py
```

---

## 11. Physics + ML Integration

This project is an example of physics-informed machine learning.

The model is not trained blindly on temperature and humidity only. It receives a physical degradation feature `k`, which is derived from crop-specific shelf-life behavior.

Physics part:

- Temperature-dependent degradation rate
- Humidity-accelerated spoilage
- Crop-specific empirical `k` values
- Degradation simulation until spoilage threshold

Machine learning part:

- LSTM learns sequence patterns
- Model predicts remaining useful life
- Separate model is trained for each crop

This improves interpretability because the input features have real engineering meaning.

---

## 12. Normalization and Training Details

Feature normalization:

```python
MinMaxScaler()
```

The input features are scaled:

```text
Temperature, humidity, k
```

The target value `RUL` is also scaled using a separate target scaler.

This is important because training directly on raw RUL values can produce large losses and unstable training. The current implementation saves:

```text
{crop}_scaler.pkl
{crop}_target_scaler.pkl
```

Training configuration:

| Parameter | Value |
|---|---|
| Model | LSTM |
| Input features | 3 |
| Hidden size | 64 |
| LSTM layers | 2 |
| Dropout | 0.2 |
| Batch size | 32 |
| Default epochs | 20 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | SmoothL1Loss |
| Gradient clipping | max norm 1.0 |
| Train-test split | 80 percent / 20 percent |

The script prints:

- Normalized training loss
- Validation RMSE in original RUL units

Example:

```text
potato Epoch 1, Loss: 0.025052, Val RMSE: 12.64
potato Epoch 2, Loss: 0.005160, Val RMSE: 10.46
potato Epoch 3, Loss: 0.003838, Val RMSE: 8.25
```

---

## 13. Model Files

Each crop has three saved files:

```text
{crop}_model.pth
{crop}_scaler.pkl
{crop}_target_scaler.pkl
```

Example:

```text
model/potato_model.pth
model/potato_scaler.pkl
model/potato_target_scaler.pkl
```

Purpose:

| File | Purpose |
|---|---|
| `.pth` | PyTorch model weights |
| `_scaler.pkl` | Input feature scaler |
| `_target_scaler.pkl` | Target RUL scaler |

During inference, the app:

1. Loads the crop model
2. Loads the input scaler
3. Loads the target scaler
4. Converts weather into model features
5. Predicts scaled RUL
6. Converts RUL back to real hours

---

## 14. Frontend Application

The frontend is built with Streamlit:

```text
frontend/app.py
```

The app allows the farmer to enter:

- Crop type
- Farm location
- Harvest date
- Harvest time
- Future weather window
- Preferred language
- Condition source

The farmer can provide location in two ways:

1. Type a location manually, such as a city or village name
2. Select a location from an interactive India map

The farmer can also choose manual storage conditions instead of weather data. This is useful when the crop is kept in:

- Cold storage
- Shaded storage
- A warehouse
- A shop or mandi storage room
- Any place where temperature and humidity are measured manually

The app then:

1. Fetches weather data
2. Builds an hourly weather timeline from harvest onward
3. Sends temperature and humidity sequence to the model
4. Predicts remaining shelf life
5. Displays estimated spoilage time
6. Shows risk classification
7. Displays weather charts and sample weather data
8. Shows storage advice
9. Plots the physics degradation curve

---

## 15. India Map Location Selection

The app includes an interactive India map using Streamlit and PyDeck.

The map shows markers for major Indian cities and farming regions. The farmer can click the nearest marker, and the app automatically fills the location field using latitude and longitude.

Example selected value:

```text
28.6139,77.209
```

WeatherAPI accepts latitude and longitude as a location query, so this can be directly used to fetch weather.

This feature improves usability for farmers who may prefer selecting a region visually instead of typing a location.

---

## 16. Real-Time and Future Weather Integration

The app uses WeatherAPI.

Streamlit Cloud secret:

```text
weather_api = "YOUR_WEATHERAPI_KEY"
```

Weather endpoints used:

| Endpoint | Purpose |
|---|---|
| `forecast.json` | Current and future hourly weather |
| `history.json` | Past weather after harvest date, if harvest was earlier |

The app uses:

- Temperature in Celsius
- Humidity in percent
- Hourly timestamps

The future forecast is used to estimate when the crop may spoil under upcoming weather conditions.

Important note:

Some WeatherAPI plans may limit access to historical weather or long forecast ranges. If the API plan does not support a requested endpoint, the app shows the API error response.

---

## 17. Manual Storage Condition Input

The app also supports manual condition input for cases where weather data does not represent the actual storage environment.

This is especially useful for cold storage. For example, a farmer may store potatoes or onions inside a controlled storage space where the temperature is much lower than outside weather.

Manual inputs:

- Storage temperature in degree Celsius
- Storage humidity in percent

When manual mode is selected, the app generates a constant hourly condition sequence from harvest time onward and sends it to the same LSTM model.

This allows the system to answer questions such as:

> If I keep this crop at 8°C and 65% humidity, when will it spoil?

This feature makes the app useful not only for open-field weather exposure, but also for storage planning.

---

## 18. Regional Language Support

The app supports regional languages using the Gemini API.

Streamlit Cloud secret:

```text
gemini_api = "YOUR_GEMINI_API_KEY"
```

Default Gemini model:

```text
gemini-2.5-flash
```

Optional override:

```text
GEMINI_MODEL=gemini-2.5-flash
```

Supported languages in the app:

- English
- Hindi
- Punjabi
- Bengali
- Marathi
- Gujarati
- Tamil
- Telugu
- Kannada
- Malayalam
- Odia
- Assamese
- Urdu

The app translates:

- Interface labels
- Crop names
- Warnings
- Prediction messages
- Risk labels
- Chart labels
- Result summaries

If Gemini is unavailable, the app falls back to English.

---

## 19. Risk Classification

The predicted time remaining is classified into three risk levels:

| Remaining time | Risk |
|---|---|
| More than 72 hours | Safe |
| 24 to 72 hours | Moderate |
| Less than 24 hours | High risk |

This helps the farmer quickly decide whether to:

- Store the crop
- Transport it soon
- Sell it immediately
- Avoid delays

---

## 20. Storage Advice

After prediction, the app gives simple storage advice.

Rules currently used:

| Condition | Advice |
|---|---|
| Temperature above 30°C | Keep the crop in shade, use ventilated storage, and avoid direct sunlight |
| Humidity above 70% | Fungal growth risk is higher, so improve ventilation and keep produce dry |
| Low cold-storage temperature | Degradation is slower, but freezing-sensitive crops should be handled carefully |

This turns the system from only a prediction model into a decision-support tool for farmers.

Why this matters:

- Farmers get direct action points
- The output is easier to understand
- The system becomes more useful in rural settings
- It connects scientific prediction with practical storage decisions

---

## 21. Physics Degradation Curve

The app plots a degradation curve:

```text
Time vs Quality C
```

The curve uses the same physics idea as the training simulation:

```text
C = C - k(T) * exp(B * RH) * dt
```

The graph also shows the spoilage threshold:

```text
C = 0.2
```

Why this is important:

- It visually demonstrates heat-transfer-based degradation
- It helps explain the engineering logic during a viva or demo
- It shows how crop quality decreases over time
- It makes the project more interpretable than a black-box ML model

---

## 22. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Machine learning | PyTorch |
| Model type | LSTM |
| Data processing | NumPy, Pandas |
| Scaling | scikit-learn MinMaxScaler |
| Frontend | Streamlit |
| Maps | PyDeck |
| Weather data | WeatherAPI |
| Translation | Gemini API |
| Configuration | Streamlit secrets |
| Model storage | `.pth` and `.pkl` files |

---

## 23. Project Structure

```text
CLL251-Project/
|
|-- dataset/
|   |-- testset.csv
|   |-- training.ipynb
|
|-- frontend/
|   |-- app.py
|
|-- model/
|   |-- training.py
|   |-- interface.py
|   |-- potato_model.pth
|   |-- potato_scaler.pkl
|   |-- potato_target_scaler.pkl
|   |-- ...
|
|-- requirements.txt
|-- README.md
```

Main files:

| File | Description |
|---|---|
| `frontend/app.py` | Streamlit application |
| `model/training.py` | Builds dataset and trains crop-specific LSTM models |
| `model/interface.py` | Loads model and performs prediction |
| `dataset/testset.csv` | Weather dataset used for model training |
| `requirements.txt` | Python dependencies |
| Streamlit secrets | Deployment API keys for WeatherAPI and Gemini |

---

## 24. Installation

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

If using macOS and Streamlit suggests installing Watchdog, it is optional:

```bash
pip install watchdog
```

---

## 25. Streamlit Cloud Secrets

For Streamlit Cloud deployment, add API keys in the app's secrets box. Use TOML format:

```text
weather_api = "YOUR_WEATHERAPI_KEY"
gemini_api = "YOUR_GEMINI_API_KEY"
```

Optional:

```text
GEMINI_MODEL = "gemini-2.5-flash"
```

Rules:

- Keep keys inside quotes
- Do not add commas
- Do not wrap the values in JSON braces
- Do not add an unnecessary section such as `[api]`

The frontend reads these values using:

```python
st.secrets["weather_api"]
st.secrets["gemini_api"]
```

For local development outside Streamlit Cloud, the app also supports OS environment variables:

```text
WEATHER_API_KEY
GEMINI_API_KEY
GEMINI_MODEL
```

Do not share API keys publicly.

---

## 26. Running the Application

Run the Streamlit app:

```bash
streamlit run frontend/app.py
```

Or force the virtual environment version:

```bash
.venv/bin/python -m streamlit run frontend/app.py
```

Streamlit will show a local URL such as:

```text
http://localhost:8501
```

or:

```text
http://localhost:8502
```

Open the URL in a browser.

---

## 27. Training the Models

Train all crop models:

```bash
python3 -m model.training
```

Train only one crop:

```bash
TRAIN_SPECIES=potato python3 -m model.training
```

Train one crop for a smaller number of epochs:

```bash
TRAIN_SPECIES=potato EPOCHS=3 python3 -m model.training
```

The training script saves:

```text
model/{crop}_model.pth
model/{crop}_scaler.pkl
model/{crop}_target_scaler.pkl
```

---

## 28. Inference Flow

When prediction is requested:

1. The user selects crop, location, harvest date, and harvest time
2. The app either fetches weather from WeatherAPI or uses manual storage conditions
3. Weather/storage data is converted into hourly temperature and humidity sequences
4. Temperature is converted from Celsius to Kelvin
5. Humidity is converted into a fraction
6. Crop-specific `k(T)` values are calculated
7. Features are padded to a maximum of 120 hours
8. Input features are scaled
9. LSTM predicts remaining useful life
10. Target scaler converts output back to real hours
11. App calculates estimated spoilage date and time
12. App displays risk category and weather/storage chart
13. App gives storage advice
14. App plots the physics degradation curve

---

## 29. Example User Flow

Example:

- Crop: Potato
- Location: Delhi
- Harvest date: Today
- Harvest time: 08:00 AM
- Future weather window: 5 days

The system fetches weather from harvest time onward and predicts:

```text
Estimated remaining shelf life: X hours
Estimated rot time: Date and time
Risk: Safe / Moderate / High risk
```

Manual cold-storage example:

- Crop: Onion
- Condition source: Manual cold storage/current conditions
- Storage temperature: 8°C
- Storage humidity: 65%
- Harvest time: Today

The system predicts shelf life under the manually entered storage condition instead of outside weather.

---

## 30. Real-World Applications

This system can help:

Farmers:

- Decide when to sell crops
- Avoid unnecessary delay
- Reduce spoilage losses
- Understand weather-based risk

Supply chains:

- Plan transport timing
- Prioritize crops that may spoil sooner
- Improve routing and scheduling

Vendors:

- Manage inventory
- Decide selling priority
- Reduce unsold spoiled goods

Society:

- Reduce food wastage
- Improve food availability
- Support rural agricultural communities

---

## 31. Innovation

This project is innovative because it:

- Combines heat transfer ideas with machine learning
- Uses crop-specific physical degradation behavior
- Uses real-time weather data
- Includes future weather forecasts
- Predicts spoilage from harvest time onward
- Supports multiple crop categories
- Provides regional language support
- Includes map-based location selection
- Supports manual cold-storage condition input
- Gives practical storage advice
- Shows a physics degradation curve
- Is designed for rural usability

The important point is that this is not a generic black-box ML model. It is guided by physical degradation behavior.

---

## 32. Limitations

Current limitations:

- Prediction depends on WeatherAPI accuracy
- Weather forecast uncertainty affects spoilage estimate
- The model assumes uniform crop storage conditions
- Actual storage container, sunlight exposure, ventilation, and packaging are not modeled
- Humidity modeling is simplified
- Crop variety differences are not included
- Microbial growth is not separately modeled
- Manual cold-storage mode assumes uniform storage conditions
- Map currently selects from predefined markers instead of arbitrary pin drop
- Historical weather availability depends on the WeatherAPI plan
- Manual storage mode assumes temperature and humidity remain constant over the selected period

---

## 33. Future Improvements

Possible future improvements:

- IoT sensor integration for live storage temperature and humidity
- Cold storage recommendation system
- Mobile app deployment
- SMS or WhatsApp alerts for farmers
- More detailed humidity and moisture modeling
- Crop variety-specific models
- Packaging and ventilation effects
- Attention-based neural networks
- Transformer-based time-series model
- Uncertainty estimation in predictions
- Direct arbitrary map pin selection
- Storage cost vs spoilage-risk optimization
- Recommendation of best sale or transport time
- Manual multi-hour temperature and humidity table upload
- Sensor-based automatic cold-storage readings

---

## 34. Final Impact Statement

This project demonstrates how heat transfer principles and machine learning can be combined to build a practical agricultural decision-support system.

By predicting crop shelf life using harvest time, weather conditions, crop-specific degradation physics, and LSTM-based time-series modeling, the system can help reduce food wastage, improve farmer income, and support rural agricultural communities.

The final vision is a simple tool that helps a farmer answer:

> When will my crop spoil, and how quickly should I act?
