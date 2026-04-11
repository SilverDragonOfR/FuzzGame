"""
Streamlit app for FuzzGame recommendation engine visualization.
Provides an interactive UI for training simulation, inference, and results.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import time

matplotlib.use("Agg")
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)

from src import SteamDataLoader, FuzzyMembership, GeneticOptimizer, SteamInference


# ─── Logging helper ───────────────────────────────────────────────────────────

def log(msg: str):
    """Print to the terminal where `streamlit run` was launched."""
    print(msg, flush=True)


# ─── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="FuzzGame - Steam Recommendation Engine",
    page_icon="🎮",
    layout="wide"
)


# ─── Shared helpers ───────────────────────────────────────────────────────────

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

    training_log = None
    log_path = os.path.join(model_dir, 'training_log.csv')
    if os.path.exists(log_path):
        training_log = pd.read_csv(log_path)

    with open(os.path.join(model_dir, 'metadata.json'), 'r') as f:
        metadata = json.load(f)

    return {
        'weights': weights,
        'fuzzy_tensor': fuzzy_tensor,
        'play_matrix': play_matrix,
        'purchase_matrix': purchase_matrix,
        'metadata': metadata,
        'fitness_history': fitness_history,
        'training_log': training_log,
    }


def compute_recommendations(play_matrix, fuzzy_tensor, weight_matrix):
    """Compute recommendation scores."""
    final_scores = np.einsum('cug,gc->ug', fuzzy_tensor, weight_matrix)
    s_min, s_max = final_scores.min(), final_scores.max()
    if s_max - s_min > 0:
        final_scores = (final_scores - s_min) / (s_max - s_min)
    return pd.DataFrame(final_scores, index=play_matrix.index, columns=play_matrix.columns)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    st.title("🎮 FuzzGame: Steam Recommendation Engine")
    st.markdown("*Hybrid Fuzzy-Genetic Algorithm for Game Recommendations*")

    st.sidebar.header("Navigation")
    page = st.sidebar.radio(
        "Select Page",
        ["🏠 Home", "🔬 Training Simulation", "🎯 Inference", "📊 Results"]
    )

    if page == "🏠 Home":
        show_home_page()
    elif page == "🔬 Training Simulation":
        show_training_page()
    elif page == "🎯 Inference":
        show_inference_page()
    else:
        show_results_page()


# ─── Home ─────────────────────────────────────────────────────────────────────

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


# ─── Training ─────────────────────────────────────────────────────────────────

def show_training_page():
    """Display training simulation page."""
    st.header("🔬 Training Simulation")
    st.markdown(
        "Watch the genetic algorithm evolve in real-time! "
        "Check your **terminal** for detailed per-generation logs."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        generations = st.slider("Generations", 10, 500, 50)
    with col2:
        num_classes = st.slider("Fuzzy Classes", 3, 7, 5)
    with col3:
        pop_size = st.slider("Population Size", 10, 50, 20)

    if st.button("🚀 Start Training Simulation", type="primary"):
        run_training_simulation(generations, num_classes, pop_size)

    model = load_cached_model()
    if model and model['fitness_history'] is not None:
        st.subheader("Previous Training History")
        show_fitness_chart(model['fitness_history'])


def run_training_simulation(generations, num_classes, pop_size):
    """Run training with live visualization and terminal logging."""

    log("=" * 65)
    log("  FuzzGame — Streamlit Training Simulation")
    log(f"  Generations: {generations}  |  Fuzzy Classes: {num_classes}  |  Pop: {pop_size}")
    log("=" * 65)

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
    training_log_rows = []

    # ── 1. Load data ──
    status_text.text("📥 Loading dataset...")
    log("[1/4] Loading and preprocessing dataset...")
    try:
        loader = SteamDataLoader('./dataset/')
        file_path = loader.download_dataset()
        play_matrix, purchase_matrix, max_val = loader.process_behaviors(file_path)
        log(f"       Dataset loaded — Users: {len(play_matrix)}, Games: {len(play_matrix.columns)}")
    except Exception as e:
        log(f"  ERROR loading data: {e}")
        st.error(f"Error loading data: {e}")
        st.info("Make sure you have Kaggle credentials configured.")
        return

    # ── 2. Fuzzification ──
    status_text.text("🔄 Fuzzifying data...")
    log(f"[2/4] Fuzzifying with {num_classes} classes...")
    fuzzifier = FuzzyMembership(max_val, num_classes=num_classes)
    fuzzy_tensor = fuzzifier.get_fuzzy_tensor(play_matrix)
    log(f"       Fuzzy tensor shape: {fuzzy_tensor.shape}")

    # ── 3. Genetic evolution ──
    status_text.text("🧬 Starting genetic evolution...")
    log(f"[3/4] Starting GA evolution for {generations} generations...")
    log("-" * 65)
    log(f"  {'Gen':>5}  {'GlobalBest':>11}  {'GenBest':>9}  {'GenMean':>9}  {'GenMin':>9}  {'MutRate':>8}")
    log("-" * 65)

    optimizer = GeneticOptimizer(
        fuzzy_tensor, purchase_matrix,
        pop_size=pop_size, generations=generations
    )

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

        # Detailed components
        _, best_acc, best_nov, best_mse = optimizer.calculate_fitness_components(
            optimizer.best_ever_chrom
        )

        gen_mean = float(np.mean(fitness_scores))
        gen_min = float(np.min(fitness_scores))

        training_log_rows.append({
            'generation': gen,
            'global_best_fitness': optimizer.max_fitness_ever,
            'gen_best_fitness': current_best,
            'gen_mean_fitness': gen_mean,
            'gen_min_fitness': gen_min,
            'gen_std_fitness': float(np.std(fitness_scores)),
            'mutation_rate': current_mutation,
            'best_accuracy': best_acc,
            'best_novelty': best_nov,
            'best_mse': best_mse,
            'stagnation_triggered': False,
        })

        # Terminal log every generation
        log(
            f"  {gen:5d}  {optimizer.max_fitness_ever:11.5f}  "
            f"{current_best:9.5f}  {gen_mean:9.5f}  {gen_min:9.5f}  "
            f"{current_mutation:8.3f}"
        )

        # Streamlit UI updates
        progress_bar.progress((gen + 1) / generations)
        status_text.text(f"🧬 Generation {gen + 1}/{generations}")
        fitness_metric.metric("Best Fitness", f"{optimizer.max_fitness_ever:.5f}")
        gen_metric.metric("Generation", f"{gen + 1}")
        mutation_metric.metric("Mutation Rate", f"{current_mutation:.3f}")

        if gen % 5 == 0 or gen == generations - 1:
            chart_placeholder.line_chart(
                pd.DataFrame({'Fitness': fitness_history}),
                width='stretch'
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
        time.sleep(0.05)

    log("-" * 65)

    best_weights = optimizer.best_ever_chrom.reshape(optimizer.num_games, optimizer.num_classes)

    # ── 4. Save ──
    status_text.text("💾 Saving model...")
    log(f"[4/4] Saving model to ./weights/ ...")
    save_training_results(
        best_weights, play_matrix, purchase_matrix,
        fuzzy_tensor, max_val, num_classes,
        fitness_history, training_log_rows
    )

    log(f"  Final Fitness: {optimizer.max_fitness_ever:.5f}")
    log("=" * 65)
    log("  Training Complete!")
    log("=" * 65)

    status_text.text("✅ Training complete!")
    st.success(f"Model trained successfully! Final fitness: {optimizer.max_fitness_ever:.5f}")
    st.balloons()


def save_training_results(weights, play_matrix, purchase_matrix,
                          fuzzy_tensor, max_val, num_classes, fitness_history,
                          training_log=None):
    """Save training results to disk."""
    output_dir = './weights'
    os.makedirs(output_dir, exist_ok=True)

    np.save(os.path.join(output_dir, 'weights.npy'), weights)
    np.save(os.path.join(output_dir, 'fuzzy_tensor.npy'), fuzzy_tensor)
    np.save(os.path.join(output_dir, 'fitness_history.npy'), np.array(fitness_history))
    play_matrix.to_csv(os.path.join(output_dir, 'play_matrix.csv'))
    purchase_matrix.to_csv(os.path.join(output_dir, 'purchase_matrix.csv'))

    if training_log:
        pd.DataFrame(training_log).to_csv(
            os.path.join(output_dir, 'training_log.csv'), index=False
        )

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
    st.line_chart(df.set_index('Generation'), width='stretch')


# ─── Inference ────────────────────────────────────────────────────────────────

def show_inference_page():
    """Display inference page for getting recommendations."""
    st.header("🎯 Get Recommendations")

    model = load_cached_model()

    if not model:
        log("[Inference] No trained model found.")
        st.error("⚠️ No trained model found!")
        st.info("Please train a model first using the Training Simulation page or run:")
        st.code("python train.py --generations 100", language="bash")
        return

    log("[Inference] Model loaded — computing recommendation scores...")
    recommendation_df = compute_recommendations(
        model['play_matrix'],
        model['fuzzy_tensor'],
        model['weights']
    )
    log(f"[Inference] Score matrix: {recommendation_df.shape}")

    engine = SteamInference(recommendation_df, model['purchase_matrix'])
    user_ids = engine.get_all_user_ids()

    col1, col2 = st.columns([2, 1])

    with col1:
        selected_user = st.selectbox("Select User ID", options=user_ids, index=0)
    with col2:
        top_n = st.slider("Number of Recommendations", 5, 20, 10)

    if st.button("🔍 Get Recommendations", type="primary"):
        show_user_recommendations(engine, selected_user, top_n)


def show_user_recommendations(engine, user_id, top_n):
    """Display recommendations for a specific user."""
    log(f"[Inference] User {user_id} — generating top-{top_n} recommendations...")

    owned_games = engine.get_user_owned_games(user_id)
    recommendations = engine.get_recommendations(user_id, top_n=top_n)

    log(f"[Inference] User {user_id} owns {len(owned_games)} games")
    log(f"[Inference] Top-{top_n} recommendations:")
    for idx, row in recommendations.iterrows():
        log(f"  {row['Game Title']:40s}  score={row['Match Score']:.4f}")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🎮 Owned Games")
        st.write(f"User {user_id} owns **{len(owned_games)}** games:")
        for i, game in enumerate(owned_games[:10], 1):
            st.write(f"{i}. {game}")
        if len(owned_games) > 10:
            st.write(f"*...and {len(owned_games) - 10} more*")

    with col2:
        st.subheader("⭐ Recommended Games")
        st.dataframe(
            recommendations.style.format({'Match Score': '{:.4f}'}),
            width='stretch',
            hide_index=True
        )

    st.subheader("📊 Score Distribution")
    st.bar_chart(
        recommendations.set_index('Game Title')['Match Score'],
        width='stretch'
    )


# ─── Results ──────────────────────────────────────────────────────────────────

def show_results_page():
    """Full results dashboard — mirrors result.ipynb inside Streamlit."""
    st.header("📊 Results & Evaluation Dashboard")

    model = load_cached_model()
    if not model:
        st.error("⚠️ No trained model found! Train a model first.")
        return

    log("[Results] Loading results dashboard...")

    weights = model['weights']
    fuzzy_tensor = model['fuzzy_tensor']
    fitness_hist = model['fitness_history']
    play_matrix = model['play_matrix']
    purchase_matrix = model['purchase_matrix']
    metadata = model['metadata']
    tlog = model['training_log']
    has_log = tlog is not None

    num_users = metadata['num_users']
    num_games = metadata['num_games']
    num_classes = metadata['num_classes']

    # Precompute shared values
    raw_scores = np.einsum('cug,gc->ug', fuzzy_tensor, weights)
    s_min, s_max = raw_scores.min(), raw_scores.max()
    norm_scores = (raw_scores - s_min) / (s_max - s_min) if s_max > s_min else raw_scores
    purchase_vals = purchase_matrix.values
    games_per_user = (purchase_matrix > 0).sum(axis=1)
    users_per_game = (purchase_matrix > 0).sum(axis=0)

    # ── Section selector ──
    section = st.selectbox("Jump to section", [
        "A — Training Graphs",
        "B — Dataset Analysis",
        "C — Model Visualisation",
        "D — Evaluation & Recommendation Quality",
        "E — Summary Statistics",
    ])

    st.divider()

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION A — Training Graphs
    # ══════════════════════════════════════════════════════════════════════════
    if section.startswith("A"):
        st.subheader("A1. Fitness Convergence Curve")
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(fitness_hist, lw=2, color='#2563eb')
        ax.fill_between(range(len(fitness_hist)), fitness_hist, alpha=0.12, color='#2563eb')
        ax.axhline(fitness_hist[-1], ls='--', color='grey', lw=1,
                   label=f'Final: {fitness_hist[-1]:.5f}')
        ax.set_xlabel('Generation'); ax.set_ylabel('Best Fitness')
        ax.set_title('GA Fitness Convergence (Best-So-Far)')
        ax.legend(); plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

        # ──────────────────────────────────────────────
        if has_log:
            st.subheader("A2. Per-Generation Fitness (Best / Mean / Min)")
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(tlog['generation'], tlog['gen_best_fitness'], lw=1.8, label='Gen Best', color='#16a34a')
            ax.plot(tlog['generation'], tlog['gen_mean_fitness'], lw=1.5, label='Gen Mean', color='#2563eb')
            ax.plot(tlog['generation'], tlog['gen_min_fitness'], lw=1.2, label='Gen Min', color='#dc2626', alpha=0.7)
            ax.fill_between(tlog['generation'], tlog['gen_min_fitness'], tlog['gen_best_fitness'],
                            alpha=0.08, color='#2563eb')
            ax.set_xlabel('Generation'); ax.set_ylabel('Fitness')
            ax.set_title('Population Fitness per Generation')
            ax.legend(); plt.tight_layout()
            st.pyplot(fig); plt.close(fig)

        # ──────────────────────────────────────────────
        st.subheader("A3. Fitness Improvement per Generation")
        deltas = np.diff(fitness_hist)
        colors = ['#16a34a' if d > 0 else '#e5e7eb' for d in deltas]
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(range(len(deltas)), deltas, color=colors, width=1.0, edgecolor='none')
        ax.axhline(0, color='black', lw=0.6)
        ax.set_xlabel('Generation'); ax.set_ylabel('Δ Fitness')
        ax.set_title('Fitness Improvement per Generation')
        plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

        # ──────────────────────────────────────────────
        if has_log:
            st.subheader("A4. Population Diversity (Fitness Std Dev)")
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(tlog['generation'], tlog['gen_std_fitness'], lw=1.5, color='#7c3aed')
            ax.fill_between(tlog['generation'], tlog['gen_std_fitness'], alpha=0.12, color='#7c3aed')
            ax.set_xlabel('Generation'); ax.set_ylabel('Std Dev of Fitness')
            ax.set_title('Population Diversity Over Generations')
            plt.tight_layout()
            st.pyplot(fig); plt.close(fig)

        # ──────────────────────────────────────────────
        if has_log:
            st.subheader("A5. Accuracy vs Novelty Components")
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(tlog['generation'], tlog['best_accuracy'], lw=1.8, label='Accuracy', color='#2563eb')
            ax.plot(tlog['generation'], tlog['best_novelty'], lw=1.8, label='Novelty', color='#ea580c')
            ax.set_xlabel('Generation'); ax.set_ylabel('Component Value')
            ax.set_title('Fitness Components — Accuracy vs Novelty (Best Chromosome)')
            ax.legend(); plt.tight_layout()
            st.pyplot(fig); plt.close(fig)

        # ──────────────────────────────────────────────
        if has_log:
            st.subheader("A6. Weighted MSE Over Training")
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(tlog['generation'], tlog['best_mse'], lw=1.5, color='#dc2626')
            ax.fill_between(tlog['generation'], tlog['best_mse'], alpha=0.1, color='#dc2626')
            ax.set_xlabel('Generation'); ax.set_ylabel('Weighted MSE')
            ax.set_title('Best Chromosome MSE Over Training')
            plt.tight_layout()
            st.pyplot(fig); plt.close(fig)

        # ──────────────────────────────────────────────
        st.subheader("A7. Fitness vs Mutation Rate")
        if has_log:
            fig, ax1 = plt.subplots(figsize=(10, 5))
            ax1.plot(tlog['generation'], tlog['global_best_fitness'], lw=2, color='#2563eb', label='Best Fitness')
            ax1.set_xlabel('Generation'); ax1.set_ylabel('Fitness', color='#2563eb')
            ax1.tick_params(axis='y', labelcolor='#2563eb')
            ax2 = ax1.twinx()
            ax2.plot(tlog['generation'], tlog['mutation_rate'], lw=1.2, color='#dc2626', alpha=0.7, label='Mutation Rate')
            ax2.set_ylabel('Mutation Rate', color='#dc2626')
            ax2.tick_params(axis='y', labelcolor='#dc2626')
            stag = tlog[tlog['stagnation_triggered'] == True]
            if len(stag):
                ax2.scatter(stag['generation'], stag['mutation_rate'], color='red', s=20, zorder=5, label='Stagnation')
            lines1, labels1 = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right')
            ax1.set_title('Fitness vs Mutation Rate (Exploration / Exploitation)')
            plt.tight_layout()
            st.pyplot(fig); plt.close(fig)
        else:
            gens = np.arange(len(fitness_hist))
            mutation_schedule = 0.2 * (1.5 + np.cos(gens * (np.pi / 10)))
            fig, ax1 = plt.subplots(figsize=(10, 5))
            ax1.plot(gens, fitness_hist, lw=2, color='#2563eb', label='Best Fitness')
            ax1.set_xlabel('Generation'); ax1.set_ylabel('Fitness', color='#2563eb')
            ax2 = ax1.twinx()
            ax2.plot(gens, mutation_schedule, lw=1.2, color='#dc2626', alpha=0.7, label='Mutation Rate')
            ax2.set_ylabel('Mutation Rate', color='#dc2626')
            lines1, labels1 = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right')
            ax1.set_title('Fitness vs Mutation Rate')
            plt.tight_layout()
            st.pyplot(fig); plt.close(fig)

        # ──────────────────────────────────────────────
        if has_log:
            st.subheader("A8. Detailed Training Log")
            display_cols = ['generation', 'global_best_fitness', 'gen_best_fitness',
                            'gen_mean_fitness', 'gen_min_fitness', 'gen_std_fitness',
                            'mutation_rate', 'best_accuracy', 'best_mse']
            st.dataframe(tlog[display_cols], width='stretch', hide_index=True)

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION B — Dataset Analysis
    # ══════════════════════════════════════════════════════════════════════════
    elif section.startswith("B"):
        st.subheader("B1. Games Owned per User & Users per Game")
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].hist(games_per_user, bins=40, color='#7c3aed', edgecolor='white', alpha=0.85)
        axes[0].axvline(games_per_user.median(), color='red', ls='--',
                        label=f'Median: {games_per_user.median():.0f}')
        axes[0].set_xlabel('Games Owned'); axes[0].set_ylabel('Number of Users')
        axes[0].set_title('Games Owned per User'); axes[0].legend()
        axes[1].hist(users_per_game, bins=40, color='#ea580c', edgecolor='white', alpha=0.85)
        axes[1].axvline(users_per_game.median(), color='red', ls='--',
                        label=f'Median: {users_per_game.median():.0f}')
        axes[1].set_xlabel('Users Who Own Game'); axes[1].set_ylabel('Number of Games')
        axes[1].set_title('Game Popularity Distribution'); axes[1].legend()
        plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

        # ──────────────────────────────────────────────
        st.subheader("B2. Playtime Distribution (Log-Normalized)")
        nonzero_play = play_matrix.values[play_matrix.values > 0]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(nonzero_play, bins=60, color='#0891b2', edgecolor='white', alpha=0.85)
        ax.axvline(np.mean(nonzero_play), color='red', ls='--',
                   label=f'Mean: {np.mean(nonzero_play):.2f}')
        ax.axvline(np.median(nonzero_play), color='orange', ls='--',
                   label=f'Median: {np.median(nonzero_play):.2f}')
        ax.set_xlabel('log1p(Playtime)'); ax.set_ylabel('Frequency')
        ax.set_title('Distribution of Non-Zero Log-Normalized Playtime')
        ax.legend(); plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

        # ──────────────────────────────────────────────
        st.subheader("B3. Matrix Sparsity")
        play_sparsity = (play_matrix.values == 0).sum() / play_matrix.size * 100
        purchase_sparsity = (purchase_matrix.values == 0).sum() / purchase_matrix.size * 100
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(['Play Matrix', 'Purchase Matrix'],
                      [play_sparsity, purchase_sparsity],
                      color=['#0891b2', '#7c3aed'], edgecolor='white', width=0.5)
        for bar, val in zip(bars, [play_sparsity, purchase_sparsity]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f'{val:.1f}%', ha='center', fontweight='bold')
        ax.set_ylabel('Zero Entries (%)'); ax.set_title('Matrix Sparsity')
        ax.set_ylim(0, 105); plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

        # ──────────────────────────────────────────────
        st.subheader("B4. Top 20 Most Popular Games")
        top_games = users_per_game.sort_values(ascending=False).head(20)
        fig, ax = plt.subplots(figsize=(10, 7))
        top_games.iloc[::-1].plot.barh(ax=ax, color='#2563eb', edgecolor='white')
        ax.set_xlabel('Number of Owners'); ax.set_title('Top 20 Games by Ownership Count')
        plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

        # ──────────────────────────────────────────────
        st.subheader("B5. Average Playtime vs Ownership Count")
        mean_playtime = play_matrix.replace(0, np.nan).mean(axis=0).fillna(0)
        ownership_count = (purchase_matrix > 0).sum(axis=0)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(ownership_count, mean_playtime, s=18, alpha=0.5,
                   color='#7c3aed', edgecolors='white', linewidths=0.3)
        ax.set_xlabel('Ownership Count')
        ax.set_ylabel('Mean log1p(Playtime) Among Players')
        ax.set_title('Game Popularity vs Average Playtime')
        plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION C — Model Visualisation
    # ══════════════════════════════════════════════════════════════════════════
    elif section.startswith("C"):
        st.subheader("C1. Fuzzy Membership Curves")
        max_val = metadata['max_val']
        centers = np.linspace(0.5, max_val, num_classes)
        sigma = (centers[1] - centers[0]) * 0.8 if num_classes > 1 else 2.0
        x = np.linspace(0, max_val, 500)
        cmap = plt.cm.viridis(np.linspace(0.15, 0.85, num_classes))
        fig, ax = plt.subplots(figsize=(10, 5))
        for i, (c, color) in enumerate(zip(centers, cmap)):
            mu = np.exp(-((x - c) ** 2) / (2 * sigma ** 2))
            ax.plot(x, mu, label=f'Class {i} (c={c:.2f})', color=color, lw=2)
            ax.fill_between(x, mu, alpha=0.06, color=color)
            ax.axvline(c, ls=':', color=color, alpha=0.4)
        ax.set_xlabel('log1p(Playtime)'); ax.set_ylabel('Membership Degree')
        ax.set_title('Gaussian Fuzzy Membership Functions')
        ax.legend(title='Fuzzy Class'); plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

        # ──────────────────────────────────────────────
        st.subheader("C2. Learned Weight Matrix Heatmap")
        fig, ax = plt.subplots(figsize=(8, max(6, num_games * 0.12)))
        sns.heatmap(weights, cmap='YlOrRd', ax=ax, cbar_kws={'label': 'Weight'})
        ax.set_xlabel('Fuzzy Class'); ax.set_ylabel('Game Index')
        ax.set_title('GA-Learned Weight Matrix')
        plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

        # ──────────────────────────────────────────────
        st.subheader("C3. Weight Distribution per Fuzzy Class")
        fig, ax = plt.subplots(figsize=(10, 5))
        weight_df = pd.DataFrame(weights, columns=[f'Class {i}' for i in range(num_classes)])
        weight_df.plot.box(ax=ax, patch_artist=True,
                           boxprops=dict(facecolor='#dbeafe'),
                           medianprops=dict(color='#2563eb', linewidth=2))
        ax.set_ylabel('Weight Value')
        ax.set_title('Weight Distribution per Fuzzy Class')
        plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION D — Evaluation & Recommendation Quality
    # ══════════════════════════════════════════════════════════════════════════
    elif section.startswith("D"):
        st.subheader("D1. Recommendation Score Distributions")
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].hist(raw_scores.ravel(), bins=80, color='#16a34a', edgecolor='white', alpha=0.85)
        axes[0].set_xlabel('Raw Score'); axes[0].set_ylabel('Frequency')
        axes[0].set_title('Raw Recommendation Scores')
        axes[1].hist(norm_scores.ravel(), bins=80, color='#2563eb', edgecolor='white', alpha=0.85)
        axes[1].set_xlabel('Normalised Score'); axes[1].set_ylabel('Frequency')
        axes[1].set_title('Min-Max Normalised Scores')
        plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

        # ──────────────────────────────────────────────
        st.subheader("D2. Precision@K, Recall@K & Hit Rate")
        K_values = [5, 10, 15, 20]
        results = {k: {'hits': 0, 'total_relevant': 0, 'users_with_hit': 0} for k in K_values}
        for i in range(num_users):
            owned_mask = purchase_vals[i] > 0
            unmasked_scores = norm_scores[i].copy()
            for k in K_values:
                top_k_idx = np.argsort(unmasked_scores)[-k:][::-1]
                hits = owned_mask[top_k_idx].sum()
                results[k]['hits'] += hits
                results[k]['total_relevant'] += owned_mask.sum()
                if hits > 0:
                    results[k]['users_with_hit'] += 1

        eval_rows = []
        for k in K_values:
            precision = results[k]['hits'] / (num_users * k)
            recall = results[k]['hits'] / results[k]['total_relevant'] if results[k]['total_relevant'] else 0
            hit_rate = results[k]['users_with_hit'] / num_users
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            eval_rows.append({'K': k, 'Precision@K': precision, 'Recall@K': recall,
                              'F1@K': f1, 'Hit Rate': hit_rate})
        eval_df = pd.DataFrame(eval_rows)
        st.dataframe(eval_df.style.format(precision=4), width='stretch', hide_index=True)

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        axes[0].bar(eval_df['K'].astype(str), eval_df['Precision@K'], color='#2563eb', edgecolor='white')
        axes[0].set_xlabel('K'); axes[0].set_ylabel('Precision'); axes[0].set_title('Precision@K')
        axes[1].bar(eval_df['K'].astype(str), eval_df['Recall@K'], color='#16a34a', edgecolor='white')
        axes[1].set_xlabel('K'); axes[1].set_ylabel('Recall'); axes[1].set_title('Recall@K')
        axes[2].bar(eval_df['K'].astype(str), eval_df['Hit Rate'], color='#ea580c', edgecolor='white')
        axes[2].set_xlabel('K'); axes[2].set_ylabel('Hit Rate'); axes[2].set_title('Hit Rate@K')
        for ax_i, col in zip(axes, ['Precision@K', 'Recall@K', 'Hit Rate']):
            for j, val in enumerate(eval_df[col]):
                ax_i.text(j, val + 0.005, f'{val:.3f}', ha='center', fontsize=10, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

        # ──────────────────────────────────────────────
        st.subheader("D3. Recommendation Diversity & Coverage")
        K = 10
        recommended_games = np.zeros(num_games, dtype=int)
        for i in range(num_users):
            scores_i = norm_scores[i].copy()
            scores_i[purchase_vals[i] > 0] = -1
            top_idx = np.argsort(scores_i)[-K:][::-1]
            recommended_games[top_idx] += 1
        coverage = (recommended_games > 0).sum() / num_games * 100

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].hist(recommended_games[recommended_games > 0], bins=40,
                     color='#0891b2', edgecolor='white', alpha=0.85)
        axes[0].set_xlabel('Times Recommended'); axes[0].set_ylabel('Number of Games')
        axes[0].set_title(f'Recommendation Frequency (Top-{K})')
        labels = ['Recommended\nat least once', 'Never\nrecommended']
        sizes = [(recommended_games > 0).sum(), (recommended_games == 0).sum()]
        axes[1].pie(sizes, labels=labels, autopct='%1.1f%%',
                    colors=['#2563eb', '#e5e7eb'], startangle=90,
                    textprops={'fontsize': 11})
        axes[1].set_title(f'Catalog Coverage = {coverage:.1f}%')
        plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

        # ──────────────────────────────────────────────
        st.subheader("D4. Score Separation — Owned vs Non-Owned")
        owned_scores = norm_scores[purchase_vals > 0]
        non_owned_scores = norm_scores[purchase_vals == 0]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(owned_scores, bins=60, alpha=0.7, label='Owned Games', color='#16a34a', density=True)
        ax.hist(non_owned_scores, bins=60, alpha=0.5, label='Non-Owned Games', color='#dc2626', density=True)
        ax.set_xlabel('Normalised Score'); ax.set_ylabel('Density')
        ax.set_title('Score Distribution — Owned vs Non-Owned Games')
        ax.legend(); plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

        c1, c2, c3 = st.columns(3)
        c1.metric("Mean Owned Score", f"{owned_scores.mean():.4f}")
        c2.metric("Mean Non-Owned Score", f"{non_owned_scores.mean():.4f}")
        c3.metric("Separation", f"{owned_scores.mean() - non_owned_scores.mean():.4f}")

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION E — Summary Statistics
    # ══════════════════════════════════════════════════════════════════════════
    elif section.startswith("E"):
        play_sparsity = (play_matrix.values == 0).sum() / play_matrix.size * 100
        purchase_sparsity = (purchase_matrix.values == 0).sum() / purchase_matrix.size * 100

        summary = {
            'Total Users': str(num_users),
            'Total Games': str(num_games),
            'Fuzzy Classes': str(num_classes),
            'Generations Trained': str(len(fitness_hist)),
            'Initial Fitness': f'{fitness_hist[0]:.5f}',
            'Final Fitness': f'{fitness_hist[-1]:.5f}',
            'Fitness Gain': f'{fitness_hist[-1] - fitness_hist[0]:.5f}',
            'Play Matrix Sparsity': f'{play_sparsity:.1f}%',
            'Purchase Matrix Sparsity': f'{purchase_sparsity:.1f}%',
            'Median Games/User': f'{games_per_user.median():.0f}',
            'Median Users/Game': f'{users_per_game.median():.0f}',
            'Mean Weight Value': f'{weights.mean():.4f}',
            'Mean Norm. Rec. Score': f'{norm_scores.mean():.4f}',
        }

        st.subheader("Summary Statistics")
        summary_df = pd.DataFrame(summary.items(), columns=['Metric', 'Value'])
        st.dataframe(summary_df, width='stretch', hide_index=True)

        st.subheader("Model Metadata")
        st.json(metadata)

    log("[Results] Dashboard rendered.")


if __name__ == "__main__":
    main()
