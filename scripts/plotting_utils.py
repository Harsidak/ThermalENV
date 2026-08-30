import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import os
from matplotlib.offsetbox import AnchoredText

# --- 1. Style Configuration ---
def set_research_style():
    """
    Sets a consistent, high-quality style for all plots.
    """
    sns.set_theme(style="whitegrid", context="paper")
    
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'DejaVu Sans', 'Liberation Sans'],
        'font.size': 12,
        'axes.titlesize': 16,
        'axes.labelsize': 14,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 12,
        'legend.title_fontsize': 13,
        'lines.linewidth': 2.5,
        'lines.markersize': 8,
        'grid.alpha': 0.3,
        'grid.linestyle': '--',
        'axes.linewidth': 1.5,
        'figure.figsize': (12, 6),
        'figure.dpi': 600,
        'savefig.dpi': 600,
        'savefig.bbox': 'tight',
        'savefig.transparent': False
    })

# --- 2. Helper Functions ---
def format_axes(ax, title=None, xlabel=None, ylabel=None):
    """
    Applies standard formatting to axes.
    """
    if title:
        ax.set_title(title, weight='bold', pad=15)
    if xlabel:
        ax.set_xlabel(xlabel, weight='bold')
    if ylabel:
        ax.set_ylabel(ylabel, weight='bold')
    
    ax.tick_params(width=1.5, length=6)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
def save_figure(fig, path, dpi=600, scale=4):
    """
    Saves the figure with high resolution and tight layout.
    Also saves a vector version with _VEC suffix.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    
    # 1. Save standard image (High DPI)
    try:
        # Check if it's a matplotlib figure
        if hasattr(fig, 'savefig'):
            fig.tight_layout()
            fig.savefig(path, dpi=dpi)
            
            # 2. Save Vector Version
            base, ext = os.path.splitext(path)
            vec_path = f"{base}_VEC.svg"
            fig.savefig(vec_path, format='svg')
            print(f"Saved figures to {path} (DPI={dpi}) and {vec_path}")
            
        # Check if it's a plotly figure (Generic check)
        elif hasattr(fig, 'write_image'):
            # For plotly, use scale
            fig.write_image(path, scale=scale)
            
            base, ext = os.path.splitext(path)
            vec_path = f"{base}_VEC.svg"
            fig.write_image(vec_path)
            print(f"Saved Plotly figures to {path} (scale={scale}) and {vec_path}")
            
    except Exception as e:
        print(f"Error saving figure {path}: {e}")

def annotate_peaks(ax, x, y, label=None, color='red', threshold=None):
    """
    Automatically annotates peaks in the data.
    """
    if len(x) != len(y):
        return
        
    y_arr = np.array(y)
    max_idx = np.argmax(y_arr)
    max_val = y_arr[max_idx]
    
    if threshold is not None and max_val < threshold:
        return # Skip if peak is below interest
        
    x_peak = list(x)[max_idx]
    
    ax.annotate(f"{max_val:.1f}", 
                xy=(x_peak, max_val), 
                xytext=(0, 10), 
                textcoords='offset points', 
                ha='center', 
                fontsize=10,
                color=color,
                fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=color))
    
    if label:
        ax.plot(x_peak, max_val, 'o', color=color, markersize=8, label=label)
    else:
        ax.plot(x_peak, max_val, 'o', color=color, markersize=8)

def add_comfort_band(ax, x, lower=20, upper=24, color='green', alpha=0.15, label="Comfort Zone"):
    """
    Adds a shaded comfort band to the plot.
    """
    ax.fill_between(x, lower, upper, color=color, alpha=alpha, label=label, zorder=0)
    ax.axhline(y=(lower+upper)/2, color=color, linestyle='--', linewidth=1.5, alpha=0.5)

def add_summary_stats(ax, data, unit="", loc='lower right'):
    """
    Adds a text box with summary statistics.
    """
    mean_val = np.mean(data)
    std_val = np.std(data)
    min_val = np.min(data)
    max_val = np.max(data)
    
    textstr = '\n'.join((
        f'Mean: {mean_val:.2f}{unit}',
        f'Std: {std_val:.2f}{unit}',
        f'Min: {min_val:.2f}{unit}',
        f'Max: {max_val:.2f}{unit}'))
        
    at = AnchoredText(textstr, prop=dict(size=10), frameon=True, loc=loc)
    at.patch.set_boxstyle("round,pad=0.,rounding_size=0.2")
    at.patch.set_alpha(0.8)
    ax.add_artist(at)
