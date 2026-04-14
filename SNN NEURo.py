
import os, zipfile
import numpy as np
import matplotlib.pyplot as plt


ZIP_PATH = "/content/Test.zip"
DATA_DIR = "/content/NMNIST_TEST"
MAX_EVENTS = 12000
TIME_STEPS = 20
V_TH_INIT = 1.0
ENERGY_PER_SPIKE = 1e-12
NUM_DEVICES = 5          
FIG_DPI = 150
PSEUDO_MASK_DENSITY = 0.8  


if not os.path.exists(DATA_DIR):
    with zipfile.ZipFile(ZIP_PATH, 'r') as z:
        z.extractall(DATA_DIR)
print("✅ Dataset ready")


def find_sample(class_folder):
    folder_path = os.path.join(DATA_DIR, class_folder)
    for root, dirs, files in os.walk(folder_path):
        for f in files:
            if f.endswith(".bin") or f.isdigit():
                return os.path.join(root, f)
    return None

classes = sorted(os.listdir(DATA_DIR))[:NUM_DEVICES]
device_samples = [find_sample(c) for c in classes]
print(f"Simulated CE devices: {classes}")


def lif_neuron(input_signal, v_th):
    tau = 0.9
    v = 0.0
    spikes = 0
    spike_contrib = np.zeros_like(input_signal)
    for i, s in enumerate(input_signal):
        v = tau*v + s
        if v >= v_th:
            spikes += 1
            spike_contrib[i] += 1
            v = 0.0
    return spikes, spike_contrib


def pseudo_encrypt(frame, density=0.8, key=42):
    np.random.seed(key)
    mask = (np.random.rand(*frame.shape) < density).astype(np.float32)
    encrypted = frame * mask
    return encrypted, mask


def federated_aggregate(frames_list):
    return np.mean(frames_list, axis=0)


results = []

for dev_idx, sample_file in enumerate(device_samples):
    raw = np.fromfile(sample_file, dtype=np.uint8)
    events = raw.reshape(-1, 5)[:MAX_EVENTS]

    x = events[:,0]
    y = events[:,1]
    pol = events[:,2]
    t = (events[:,3].astype(np.int32)<<8) | events[:,4]

  
    frame = np.zeros((28,28),dtype=np.float32)
    for xi, yi in zip(x,y):
        if xi<28 and yi<28:
            frame[yi,xi] += 1
    frame /= frame.max()+1e-9

   
    v_th = V_TH_INIT
    spike_hist=[]
    energy_hist=[]
    threshold_hist=[]
    pixel_contrib=np.zeros_like(frame.flatten())
    hci_feedback = np.random.choice([-0.05,0,0.05], size=TIME_STEPS)

    signal = frame.flatten()
    for step in range(TIME_STEPS):
        spikes, contrib = lif_neuron(signal, v_th)
        energy = spikes*ENERGY_PER_SPIKE
        spike_hist.append(spikes)
        energy_hist.append(energy)
        threshold_hist.append(v_th)
        pixel_contrib += contrib

        
        if spikes>120: v_th+=0.1
        else: v_th-=0.05
        v_th += hci_feedback[step]
        v_th = np.clip(v_th,0.5,2.0)

    pixel_map = pixel_contrib.reshape(28,28)
    pixel_map /= pixel_map.max()+1e-9

  
    encrypted_frame, mask = pseudo_encrypt(frame, density=PSEUDO_MASK_DENSITY)
    signal_power = np.sum(frame**2)
    noise_power = np.sum((frame-encrypted_frame)**2)+1e-12
    snr_db = 10*np.log10(signal_power/noise_power)

    results.append({
        "device": classes[dev_idx],
        "frame": frame,
        "encrypted_frame": encrypted_frame,
        "pixel_map": pixel_map,
        "spike_hist": spike_hist,
        "energy_hist": energy_hist,
        "threshold_hist": threshold_hist,
        "t": t,
        "y": y,
        "pol": pol,
        "snr_db": snr_db,
        "hci_feedback": hci_feedback
    })


federated_model = federated_aggregate([r["frame"] for r in results])

plt.figure(figsize=(4,4),dpi=FIG_DPI)
plt.imshow(federated_model,cmap="plasma")
plt.title("Federated Aggregated Event Frame")
plt.axis("off")
plt.colorbar()
plt.show()


for r in results:
    dev = r["device"]

   
    plt.figure(figsize=(6,4),dpi=FIG_DPI)
    plt.plot(r["spike_hist"],label="Spikes")
    plt.plot(r["energy_hist"],label="Energy Proxy")
    plt.plot(r["threshold_hist"],label="Agentic Threshold")
    plt.xlabel("Iteration (Time Steps)")
    plt.ylabel("Value")
    plt.title(f"Device {dev} - Real-Time Metrics")
    plt.grid(True,linestyle="--",alpha=0.5)
    plt.legend()
    plt.show()

 
    plt.figure(figsize=(4,4),dpi=FIG_DPI)
    plt.imshow(r["pixel_map"],cmap="viridis")
    plt.title(f"Device {dev} - Spike Contribution (Explainable)")
    plt.axis("off")
    plt.colorbar()
    plt.show()


    plt.figure(figsize=(4,3),dpi=FIG_DPI)
    plt.bar([0],[r["snr_db"]])
    plt.xticks([0],[f"{dev}"])
    plt.ylabel("SNR (dB)")
    plt.title(f"Device {dev} - Pseudo-Secure Transmission Metric")
    plt.ylim(0,25)
    plt.grid(axis="y",linestyle="--",alpha=0.5)
    plt.show()

import pandas as pd
summary=[]
for r in results:
    avg_spikes = int(np.mean(r["spike_hist"]))
    avg_energy = np.mean(r["energy_hist"])
    snr = r["snr_db"]
    summary.append({
        "Device": r["device"],
        "Avg Spikes": avg_spikes,
        "Avg Energy (J)": avg_energy,
        "SNR (dB)": snr
    })

df_summary = pd.DataFrame(summary)
print("\n📊 CE Devices Summary Table")
display(df_summary)
