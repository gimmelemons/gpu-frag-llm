import csv
import matplotlib.pyplot as plt
from collections import Counter
import numpy as np

def plot_gpu_contiguity_csv(filename):
    # Mapping string page sizes to their hex byte values
    # Standard sizes found in NVIDIA/AMD sources [1-3]
    size_map = {
        "4KB": 0x1000,
        "64KB": 0x10000,
        "2MB": 0x200000
    }
    
    mappings = []
    
    try:
        with open(filename, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                va = int(row['va'], 16)
                pa = int(row['pa'], 16)
                # Get the numeric size or default to 4KB if unknown
                size_str = row['page_size'].strip().upper()
                page_size = size_map.get(size_str, 0x1000)
                mappings.append({'va': va, 'pa': pa, 'size': page_size})
    except FileNotFoundError:
        print(f"Error: {filename} not found.")
        return
    except KeyError as e:
        print(f"Error: Missing column in CSV: {e}")
        return

    if not mappings:
        print("No valid mappings found.")
        return

    run_lengths = []
    current_run = 1

    for i in range(1, len(mappings)):
        prev = mappings[i-1]
        curr = mappings[i]
        
        # Calculate differences
        va_diff = curr['va'] - prev['va']
        pa_diff = curr['pa'] - prev['pa']
        
        # A run is contiguous if:
        # 1. The VA increments exactly by the previous entry's page size
        # 2. The PA increments OR decrements by that same size
        # 3. The page size remains consistent within the run
        if (va_diff == prev['size'] and 
            abs(pa_diff) == prev['size'] and 
            curr['size'] == prev['size']):
            current_run += 1
        else:
            run_lengths.append(current_run)
            current_run = 1
    
    run_lengths.append(current_run)

    # Prepare Data for Graph
    dist = Counter(run_lengths)
    x_vals = np.array(sorted(dist.keys()))
    y_vals = [dist[x] for x in x_vals]

    widths = x_vals * 0.1
    # Create the Plot
    plt.figure(figsize=(12, 6)) # Increased width
    plt.bar(x_vals, y_vals, color='lightcoral', edgecolor='maroon', width=widths)
    
    # Use Log Scale (Base 2) to naturally space 1, 2, 4, 8, 16
    plt.xscale('log', base=2) 

    # Generate the power-of-two labels requested: 2, 4, 8, 16, 32, 64, 128, 256, 512
    x_ticks = [2**i for i in range(1, 12)]
    #plt.xlim(1, 512)  # Force axis to 512 regardless of data presence
    #plt.ylim(0, 50)  # Force axis to 512 regardless of data presence

    # Explicitly label the key architectural points of interest
    plt.xticks(x_ticks, x_ticks) # Only show the requested labels
    plt.xlabel('Contiguous Chunk Size (2MB pages)')
    plt.ylabel('Frequency (Count)')
    #plt.title('')
    #plt.xticks(x_vals)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.savefig("csv_contiguity_distribution.png")
    print("Graph saved as csv_contiguity_distribution.png")
    plt.show()

if __name__ == "__main__":
    # Ensure the filename matches your actual file
    plot_gpu_contiguity_csv("va_pa_sorted_01.csv")

