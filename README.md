# FuzzGame: Hybrid Fuzzy-Genetic Steam Recommendation Engine

FuzzGame is a recommendation engine for Steam games that combines **Fuzzy Logic** and **Genetic Algorithms** to predict user preferences. By transforming continuous playtime data into fuzzy membership classes and optimizing recommendation weights through evolution, the system provides personalized game suggestions.

## Features

- **Automated Data Pipeline**: Fetches and processes the Steam 200k dataset directly from Kaggle.
- **Fuzzy Membership Transformation**: Uses Gaussian functions to map raw playtime into distinct behavioral classes (e.g., Casual, Regular, Hardcore).
- **Genetic Optimization**: Employs a Genetic Algorithm (GA) with tournament selection, uniform crossover, and cyclical mutation to find the optimal weight matrix for recommendations.
- **Novelty-Aware Fitness**: The GA's fitness function balances prediction accuracy with item novelty to ensure diverse recommendations.
- **Efficient Inference**: Utilizes optimized matrix operations (`np.einsum`) for high-speed score calculation.
- **Streamlit UI**: Interactive web interface for training simulation and inference.

## Project Structure

```
FuzzGame/
├── src/                      # Source code package
│   ├── __init__.py
│   ├── data_loader.py        # Dataset downloading and preprocessing
│   ├── fuzzy_membership.py   # Gaussian fuzzification
│   ├── genetic_optimiser.py  # Genetic Algorithm optimizer
│   └── inference.py          # Recommendation inference engine
├── train.py                  # Training script (saves weights)
├── infer.py                  # Inference script (loads weights)
├── app.py                    # Streamlit web application
├── requirements.txt
├── weights/                  # Saved model weights (created after training)
└── dataset/                  # Downloaded dataset cache
```

## Architecture

The project is structured into several modular components:

- `src/data_loader.py`: Handles dataset downloading, cleaning, and user-item matrix generation.
- `src/fuzzy_membership.py`: Implements Gaussian fuzzification of playtime data into a 3D tensor.
- `src/genetic_optimiser.py`: Contains the Genetic Algorithm for weight optimization, featuring elitism and exploration triggers.
- `src/inference.py`: Provides the logic for generating ranked recommendations while filtering out already owned games.
- `train.py`: Training script that saves model weights for later inference.
- `infer.py`: Inference script that loads pre-trained weights and generates recommendations.
- `app.py`: Streamlit web app for interactive training simulation and inference.

## Diagram

```mermaid
graph TD
    %% Styling
    classDef data fill:#ffffff,stroke:#01579b,stroke-width:2px;
    classDef process fill:#ffffff,stroke:#4a148c,stroke-width:2px;
    classDef ga fill:#ffffff,stroke:#1b5e20,stroke-width:2px;
    classDef result fill:#ffffff,stroke:#e65100,stroke-width:2px;

    subgraph "1. Data Acquisition (data_loader.py)"
        Raw[Steam 200k Dataset] --> Filter["Filter: Games >10 Users<br/>Users >5 Purchases"]
        Filter --> Split{Split Data}
        Split -->|Playtime Data| PlayMatrix["Play Matrix<br/>(Implicit Feedback)"]
        Split -->|Purchase Data| PurchMatrix["Purchase Matrix<br/>(Ground Truth)"]
    end

    subgraph "2. Fuzzification (fuzzy_membership.py)"
        PlayMatrix --> LogNorm[Log-Normalization]
        LogNorm --> Gaussian[Gaussian Membership Function]
        Gaussian --> Tensor["3D Fuzzy Tensor<br/>(Classes x Users x Games)"]
    end

    subgraph "3. Genetic Optimization (genetic_optimiser.py)"
        Tensor --> InitPop["Initialize Population<br/>(Random Weights)"]
        InitPop --> Fitness

        subgraph "Evolutionary Loop"
            Fitness["Calculate Fitness:<br/>Accuracy (MSE) + Novelty"]
            Fitness --> Selection[Tournament Selection]
            Selection --> CrossMut["Uniform Crossover &<br/>Cyclical Mutation"]
            CrossMut --> NewGen[New Generation]
            NewGen --> Fitness
        end

        Fitness -->|Max Generations Reached| BestWeights[Optimal Weight Matrix]
    end

    subgraph "4. Inference (inference.py)"
        BestWeights --> Calc["Tensor Contraction<br/>(np.einsum)"]
        Tensor --> Calc
        Calc --> RawScores[Raw Recommendation Scores]
        RawScores --> Masking[Mask Owned Games]
        PurchMatrix --> Masking
        Masking --> FinalRecs((Top-N Recommendations))
    end

    %% Connect ground truth to fitness for evaluation
    PurchMatrix -.-> Fitness

    class Raw,PlayMatrix,PurchMatrix,Tensor,BestWeights data;
    class LogNorm,Gaussian,Calc,Masking process;
    class InitPop,Fitness,Selection,CrossMut,NewGen ga;
    class FinalRecs result;
```

## Installation

1. Clone the repository:

   ```bash
   git clone <repository-url>
   cd FuzzGame
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Streamlit Setup

To run the interactive web application:

```bash
# Install Streamlit (if not already installed)
pip install streamlit

# Run the Streamlit app
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

## Usage

### Training

Train the model and save weights:

```bash
# Basic training (100 generations)
python train.py

# Custom training
python train.py --generations 500 --num-classes 5 --output-dir ./weights
```

### Inference

Load trained weights and get recommendations:

```bash
# Get recommendations for first user
python infer.py

# Get recommendations for specific user
python infer.py --user-id 12345 --top-n 15

# List all available users
python infer.py --list-users
```

### How it Works

1. **Data Loading**: The system downloads the dataset and filters for games with at least 10 users and users with at least 5 purchases to ensure data quality.
2. **Fuzzification**: Playtime is log-normalized and mapped to fuzzy classes. Each user-game pair receives membership scores for each class (e.g., how "Hardcore" a user's session was).
3. **Evolution**: The GA evolves weights for each game across the fuzzy classes. It rewards weights that correctly predict which games a user eventually purchased.
4. **Recommendation**: For a target user, the system calculates a match score for all unowned games and returns the top 10 results.

## Requirements

- Python 3.x
- NumPy
- Pandas
- KaggleHub
- Streamlit

## License

This project is open-source and available under the MIT License.
