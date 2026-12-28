import numpy as np
from sklearn.preprocessing import MinMaxScaler

class DataProcessing:

    def __init__(self):
        self.scaler = MinMaxScaler()
        self.processed_data = {}

    def process_file(self, file_name):
        raw_data = np.loadtxt(f"Data/{file_name}")
        time = raw_data[:, 0]
        features = raw_data[:, 1:]
        scaled_features = self.scaler.fit_transform(features)
        variable_name = file_name[:-4]
        self.processed_data[variable_name] = {"time": time, "features": scaled_features}
    
    def process_all_files(self, data_files):
        for file_name in data_files:
            self.process_file(file_name)

    def get_processed_data(self, variable_name):
        return self.processed_data.get(variable_name, None)

if __name__ == "__main__":
    data_files = ["Bx.txt","By.txt", "Bz.txt",
                  "Ce.txt","Ci.txt", "Cn.txt", 
                  "nn.txt", "ne.txt", "potential.txt",
                  "uex.txt", "uey.txt", "uez.txt"]
    
    data_processor = DataProcessing()
    data_processor.process_all_files(data_files)
    magneticFieldX = data_processor.get_processed_data("Bx")
    magneticFieldY = data_processor.get_processed_data("By")
    magneticFieldZ = data_processor.get_processed_data("Bz")
    electronAvgSpeed = data_processor.get_processed_data("Ce")
    ionAvgSpeed = data_processor.get_processed_data("Ci")
    neutralAvgSpeed = data_processor.get_processed_data("Cn")
    neutralNumDensity = data_processor.get_processed_data("nn")
    electronNumDensity = data_processor.get_processed_data("ne")
    plasmaPotential = data_processor.get_processed_data("potential")
    electronVelocityX = data_processor.get_processed_data("uex")
    electronVelocityY = data_processor.get_processed_data("uey")
    electronVelocityZ = data_processor.get_processed_data("uez")