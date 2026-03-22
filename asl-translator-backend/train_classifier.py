import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier

# Load dataset
data_dict = pickle.load(open('data.pickle', 'rb'))

data = np.asarray(data_dict['data'])
labels = np.asarray(data_dict['labels'])

# Train model
model = RandomForestClassifier()
model.fit(data, labels)

# Save trained model
with open('model.p', 'wb') as f:
    pickle.dump({'model': model}, f)

print("Model trained successfully!")