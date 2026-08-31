# Prediction-Informed Traffic Accident Hotspot Analysis using Multi-Task Deep Learning

A prediction-to-hotspot analysis pipeline that connects accident-risk predictions with spatial clustering to identify and classify high-risk traffic accident hotspots.

## Overview

This project extends traffic accident risk prediction into a spatial decision-support workflow. Instead of treating model predictions as isolated records, the system uses predicted high-risk events as inputs to density-based spatial clustering.

The workflow combines accident-risk prediction outputs with **Haversine-distance DBSCAN** to detect geographically concentrated hotspot regions and then assigns a risk category to each resulting cluster.

## Key Features

- Prediction-to-hotspot integration pipeline
- High-risk accident record filtering
- Geospatial clustering using Haversine distance
- DBSCAN-based hotspot detection
- Cluster-level risk categorization
- Multi-task deep learning prediction outputs as the upstream input
- Python-based data processing and analysis workflow

## Results

The implemented analysis processed:

- **8,655** high-risk accident records
- **78** spatial hotspot clusters identified
- **17,372** prediction records associated with hotspots
- **78** clusters classified by risk level

### Hotspot Risk Distribution

| Risk Level | Clusters |
|---|---:|
| Low | 20 |
| Moderate | 38 |
| High | 20 |
| **Total** | **78** |

## Methodology

```text
Historical / Prediction Data
            |
            v
   Accident Risk Prediction
            |
            v
     High-Risk Filtering
            |
            v
 Haversine Distance Calculation
            |
            v
     DBSCAN Clustering
            |
            v
   Spatial Hotspot Detection
            |
            v
    Cluster Risk Scoring
            |
            v
 Low / Moderate / High Risk
```

### Haversine DBSCAN

Standard Euclidean distance is not directly appropriate for geographic latitude/longitude coordinates. The project therefore uses Haversine distance to measure geographic separation before applying DBSCAN.

DBSCAN groups dense observations into clusters while treating sufficiently isolated observations as noise. This is useful for hotspot analysis because the number of clusters does not have to be specified in advance.

## Multi-Task Prediction Context

The upstream prediction component is designed as a multi-task deep learning framework for concurrent accident-risk and crash-severity prediction. The model architecture combines **1D CNN, BiLSTM, and self-attention** to capture local feature patterns, temporal dependencies, and attention-weighted contextual information.

The hotspot component in this repository uses the resulting prediction records for downstream spatial analysis.

## Technology Stack

- Python
- TensorFlow
- Keras
- Scikit-learn
- Pandas
- NumPy
- DBSCAN
- Haversine distance
- Google Colab

## Project Structure

```text
traffic-accident-hotspot-analysis/
├── data/                  # Dataset files or dataset instructions
├── notebooks/             # Model training and hotspot analysis notebooks
├── src/                   # Processing and analysis modules
├── results/               # Generated cluster / analysis outputs
├── figures/               # Visualizations
├── requirements.txt       # Python dependencies
├── .gitignore
└── README.md
```

The final structure may vary according to the implementation pushed to this repository.

## Installation

```bash
git clone https://github.com/adithya-aadi-10/traffic-accident-hotspot-analysis.git
cd traffic-accident-hotspot-analysis
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

The analysis workflow consists of:

1. Loading the prediction records.
2. Selecting high-risk accident predictions.
3. Preparing geographic coordinates.
4. Computing geographic distances using the Haversine metric.
5. Running DBSCAN to detect spatially dense clusters.
6. Associating prediction records with discovered hotspots.
7. Assigning Low, Moderate, or High risk categories to the clusters.
8. Exporting results and visualizations.

## Interpretation

The resulting hotspots provide a spatial view of where high-risk prediction events concentrate. The cluster-level categorization can support downstream traffic-safety analysis, prioritization of high-risk areas, and future integration with real-time traffic decision-support systems.

## Important Notes

- The reported record and cluster counts correspond to the implemented analysis and its specific input data.
- The hotspot results depend on the DBSCAN parameters, geographic coordinates, and prediction filtering strategy used in the experiment.
- Dataset files should not be committed when they are too large, private, or subject to licensing restrictions.

## Future Improvements

- Interactive map-based hotspot visualization
- Temporal hotspot analysis
- Real-time prediction-to-hotspot updates
- Automated model retraining
- Explainable AI for upstream risk predictions
- Integration with traffic and weather streaming data

## Author

**Katamoni Adithya**

Computer Science Engineering

GitHub: https://github.com/adithya-aadi-10
