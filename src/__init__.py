# FuzzGame - Hybrid Fuzzy-Genetic Steam Recommendation Engine
from .data_loader import SteamDataLoader
from .fuzzy_membership import FuzzyMembership
from .genetic_optimiser import GeneticOptimizer
from .inference import SteamInference

__all__ = [
    'SteamDataLoader',
    'FuzzyMembership', 
    'GeneticOptimizer',
    'SteamInference'
]
