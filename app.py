"""
Streamlit app for FuzzGame recommendation engine visualization.
Provides an interactive UI for training simulation and inference.
"""

import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import time

from src import SteamDataLoader, FuzzyMembership, GeneticOptimizer, SteamInference


# Page config
st.set_page_config(
    page_title="FuzzGame - Steam Recommendation Engine",
    page_icon="🎮",
    layout="wide"
)


def load_cached_model():
    """Load pre-trained model if available."""
    model_dir = './weights'
    if not os.path.exists(os.path.join(model_dir, 'weights.npy')):
        return None
    
    weights = np.load(os.path.join(model_dir, 'weights.npy'))
    fuzzy_tensor = np.load(os.path.join(model_dir, 'fuzzy_tensor.npy'))
    play_matrix = pd.read_csv(os.path.join(model_dir, 'play_matrix.csv'), index_col=0)
    purchase_matrix = pd.read_csv(os.path.join(model_dir, 'purchase_matrix.csv'), index_col=0)
    
    fitness_history = None
    if os.path.exists(os.path.join(model_dir, 'fitness_history.npy')):
        fitness_history = np.load(os.path.join(model_dir, 'fitness_history.npy'))
    
    with open(os.path.join(model_dir, 'metadata.json'), 'r') as f:
        metadata = json.load(f)
    
    return {
        'weights': weights,
        'fuzzy_tensor': fuzzy_tensor,
        'play_matrix': play_matrix,
        'purchase_matrix': purchase_matrix,
        'metadata': metadata,
        'fitness_history': fitness_history
    }


def compute_recommendations(play_matrix, fuzzy_tensor, weight_matrix):
    """Compute recommendation scores."""
    final_scores = np.einsum('cug,gc->ug', fuzzy_tensor, weight_matrix)
    s_min, s_max = final_scores.min(), final_scores.max()
    if s_max - s_min > 0:
        final_scores = (final_scores - s_min) / (s_max - s_min)
    return pd.DataFrame(final_scores, index=play_matrix.index, columns=play_matrix.columns)


def main():
    st.title("🎮 FuzzGame: Steam Recommendation Engine")
    st.markdown("*Hybrid Fuzzy-Genetic Algorithm for Game Recommendations*")
    
    # Sidebar
    st.sidebar.header("Navigation")
    page = st.sidebar.radio("Select Page", ["🏠 Home", "🔬 Training Simulation", "🎯 Inference"])
    
    if page == "🏠 Home":
        show_home_page()
    elif page == "🔬 Training Simulation":
        show_training_page()
    else:
        show_inference_page()


def show_home_page():
    """Display home page with project overview."""
    st.header("Welcome to FuzzGame")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("About")
        st.markdown("""
        FuzzGame is a recommendation engine that combines:
        - **Fuzzy Logic**: Transform playtime data into behavioral classes
        - **Genetic Algorithms**: Evolve optimal recommendation weights
        
        The system predicts which games a user might enjoy based on their 
        playing patterns and purchase history.
        """)
        
        st.subheader("How It Works")
        st.markdown("""
        1. **Data Loading**: Process Steam gaming data
        2. **Fuzzification**: Map playtime to fuzzy classes (Casual → Hardcore)
        3. **Evolution**: Train weights using genetic algorithm
        4. **Inference**: Generate personalized recommendations
        """)
    
    with col2:
        st.subheader("Model Status")
        model = load_cached_model()
        
        if model:
            st.success("✅ Pre-trained model found!")
            st.json(model['metadata'])
        else:
            st.warning("⚠️ No pre-trained model found. Run training first.")
            st.code("python train.py --generations 100", language="bash")


def show_training_page():
    """Display training simulation page."""
    st.header("🔬 Training Simulation")
    
    st.markdown("""
    Watch the genetic algorithm evolve in real-time! This simulation shows 
    how the fitness score improves across generations.
    """)
    
    # Training parameters
    col1, col2, col3 = st.columns(3)
    with col1:
        generations = st.slider("Generations", 10, 500, 50)
    with col2:
        num_classes = st.slider("Fuzzy Classes", 3, 7, 5)
    with col3:
        pop_size = st.slider("Population Size", 10, 50, 20)
    
    if st.button("🚀 Start Training Simulation", type="primary"):
        run_training_simulation(generations, num_classes, pop_size)
    
    # Show existing training history if available
    model = load_cached_model()
    if model and model['fitness_history'] is not None:
        st.subheader("Previous Training History")
        show_fitness_chart(model['fitness_history'])


def run_training_simulation(generations, num_classes, pop_size):
    """Run training with live visualization."""
    progress_bar = st.progress(0)
    status_text = st.empty()
    chart_placeholder = st.empty()
    metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
    
    with metrics_col1:
        fitness_metric = st.empty()
    with metrics_col2:
        gen_metric = st.empty()
    with metrics_col3:
        mutation_metric = st.empty()
    
    fitness_history = []
    
    # Load data
    status_text.text("📥 Loading dataset...")
    try:
        loader = SteamDataLoader('./dataset/')
        file_path = loader.download_dataset()
        play_matrix, purchase_matrix, max_val = loader.process_behaviors(file_path)
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.info("Make sure you have Kaggle credentials configured.")
        return
    
    # Fuzzification
    status_text.text("🔄 Fuzzifying data...")
    fuzzifier = FuzzyMembership(max_val, num_classes=num_classes)
    fuzzy_tensor = fuzzifier.get_fuzzy_tensor(play_matrix)
    
    # Training
    status_text.text("🧬 Starting genetic evolution...")
    optimizer = GeneticOptimizer(fuzzy_tensor, purchase_matrix, 
                                  pop_size=pop_size, generations=generations)
    
    # Initialize population
    population = np.random.rand(optimizer.pop_size, optimizer.gene_length)
    initial_scores = np.array([optimizer.calculate_fitness(c) for c in population])
    optimizer.best_ever_chrom = population[np.argmax(initial_scores)].copy()
    optimizer.max_fitness_ever = np.max(initial_scores)
    
    for gen in range(generations):
        fitness_scores = np.array([optimizer.calculate_fitness(chrom) for chrom in population])
        current_best = np.max(fitness_scores)
        
        if current_best > optimizer.max_fitness_ever:
            optimizer.max_fitness_ever = current_best
            optimizer.best_ever_chrom = population[np.argmax(fitness_scores)].copy()
        
        fitness_history.append(optimizer.max_fitness_ever)
        
        # Cyclical mutation
        cycle = np.cos(gen * (np.pi / 10))
        current_mutation = optimizer.base_mutation_rate * (1.5 + cycle)
        
        # Update UI
        progress_bar.progress((gen + 1) / generations)
        status_text.text(f"🧬 Generation {gen + 1}/{generations}")
        fitness_metric.metric("Best Fitness", f"{optimizer.max_fitness_ever:.5f}")
        gen_metric.metric("Generation", f"{gen + 1}")
        mutation_metric.metric("Mutation Rate", f"{current_mutation:.3f}")
        
        # Update chart
        if gen % 5 == 0 or gen == generations - 1:
            chart_placeholder.line_chart(
                pd.DataFrame({'Fitness': fitness_history}),
                use_container_width=True
            )
        
        # Evolution step
        next_generation = [optimizer.best_ever_chrom.flatten()]
        
        while len(next_generation) < optimizer.pop_size:
            def tournament():
                idx = np.random.choice(optimizer.pop_size, 3)
                return population[idx[np.argmax(fitness_scores[idx])]]
            
            p1, p2 = tournament(), tournament()
            mask = np.random.rand(optimizer.gene_length) > 0.5
            child = np.where(mask, p1, p2)
            
            if np.random.rand() < current_mutation:
                child = np.clip(child + np.random.normal(0, 0.15, optimizer.gene_length), 0, 1)
            
            next_generation.append(child)
        
        population = np.array(next_generation)
        time.sleep(0.05)  # Small delay for visualization
    
    best_weights = optimizer.best_ever_chrom.reshape(optimizer.num_games, optimizer.num_classes)
    
    # Save model
    status_text.text("💾 Saving model...")
    save_training_results(best_weights, play_matrix, purchase_matrix, 
                          fuzzy_tensor, max_val, num_classes, fitness_history)
    
    status_text.text("✅ Training complete!")
    st.success(f"Model trained successfully! Final fitness: {optimizer.max_fitness_ever:.5f}")
    st.balloons()


def save_training_results(weights, play_matrix, purchase_matrix, 
                          fuzzy_tensor, max_val, num_classes, fitness_history):
    """Save training results to disk."""
    output_dir = './weights'
    os.makedirs(output_dir, exist_ok=True)
    
    np.save(os.path.join(output_dir, 'weights.npy'), weights)
    np.save(os.path.join(output_dir, 'fuzzy_tensor.npy'), fuzzy_tensor)
    np.save(os.path.join(output_dir, 'fitness_history.npy'), np.array(fitness_history))
    play_matrix.to_csv(os.path.join(output_dir, 'play_matrix.csv'))
    purchase_matrix.to_csv(os.path.join(output_dir, 'purchase_matrix.csv'))
    
    metadata = {
        'max_val': float(max_val),
        'num_classes': num_classes,
        'num_users': len(play_matrix),
        'num_games': len(play_matrix.columns),
        'weight_shape': list(weights.shape),
        'final_fitness': float(fitness_history[-1])
    }
    
    with open(os.path.join(output_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)


def show_fitness_chart(fitness_history):
    """Display fitness history chart."""
    df = pd.DataFrame({
        'Generation': range(len(fitness_history)),
        'Fitness': fitness_history
    })
    st.line_chart(df.set_index('Generation'), use_container_width=True)


def show_inference_page():
    """Display inference page for getting recommendations."""
    st.header("🎯 Get Recommendations")
    
    model = load_cached_model()
    
    if not model:
        st.error("⚠️ No trained model found!")
        st.info("Please train a model first using the Training Simulation page or run:")
        st.code("python train.py --generations 100", language="bash")
        return
    
    # Compute recommendations
    recommendation_df = compute_recommendations(
        model['play_matrix'], 
        model['fuzzy_tensor'], 
        model['weights']
    )
    
    engine = SteamInference(recommendation_df, model['purchase_matrix'])
    user_ids = engine.get_all_user_ids()
    
    # User selection
    col1, col2 = st.columns([2, 1])
    
    with col1:
        selected_user = st.selectbox(
            "Select User ID",
            options=user_ids,
            index=0
        )
    
    with col2:
        top_n = st.slider("Number of Recommendations", 5, 20, 10)
    
    if st.button("🔍 Get Recommendations", type="primary"):
        show_user_recommendations(engine, selected_user, top_n)


def show_user_recommendations(engine, user_id, top_n):
    """Display recommendations for a specific user."""
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎮 Owned Games")
        owned_games = engine.get_user_owned_games(user_id)
        st.write(f"User {user_id} owns **{len(owned_games)}** games:")
        
        # Display as a nice list
        for i, game in enumerate(owned_games[:10], 1):
            st.write(f"{i}. {game}")
        if len(owned_games) > 10:
            st.write(f"*...and {len(owned_games) - 10} more*")
    
    with col2:
        st.subheader("⭐ Recommended Games")
        recommendations = engine.get_recommendations(user_id, top_n=top_n)
        
        # Display as a formatted table
        st.dataframe(
            recommendations.style.format({'Match Score': '{:.4f}'}),
            use_container_width=True,
            hide_index=True
        )
    
    # Visualization
    st.subheader("📊 Score Distribution")
    st.bar_chart(
        recommendations.set_index('Game Title')['Match Score'],
        use_container_width=True
    )


if __name__ == "__main__":
    main()
