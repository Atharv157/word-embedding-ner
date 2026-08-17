
#########################################  Code for Plotting loss of different dimension on fixed hyperparameters ##############################################
import os
import matplotlib.pyplot as plt
import json
BASE_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../Non_Unique")
)
# Load the data
with open(os.path.join(BASE_PATH, "final_dimensions_loss_nonunique.json"), "r") as f:
    data = json.load(f)
# with open(r'C:\MS sem-4\CS_728\Final_task_1\Non_Unique\final_dimensions_loss_nonunique.json', 'r') as f:
#     data = json.load(f)
dims = sorted(data.keys(), key=lambda x: int(x.split('_')[1]))

                                         # 1. Combined plot for all dimensions
plt.figure(figsize=(10, 6))
for dim in dims:
    plt.plot(range(1, len(data[dim]) + 1), data[dim], label=dim)
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title(" Loss Trend for Different Dimension on best parameter")
plt.legend()
plt.grid(True)
plt.savefig("Combined_Loss_Plot.png")
plt.show()

                                              # 2. 2x2 Grid plot
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes_flat = axes.flatten()

for i, dim in enumerate(dims):
    ax = axes_flat[i]
    ax.plot(range(1, len(data[dim]) + 1), data[dim], color=f'C{i}', linewidth=2)
    ax.set_title(f"Dimension: {dim}")
    ax.set_xlabel("Epochs")
    ax.set_ylabel("Loss")
    ax.grid(True, linestyle='--', alpha=0.6)

plt.suptitle("Seperate_loss_plots", fontsize=16)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig("Seperate_loss_plots.png")
plt.show()


