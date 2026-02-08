import numpy as np


class FuzzyMembership:
    """Gaussian fuzzy membership function for playtime classification."""
    
    def __init__(self, max_val, num_classes=5): 
        self.max_val = max_val
        self.num_classes = num_classes
        
        # Starts at 0.5 to keep 'unplayed' games from dominating the first class
        self.centers = np.linspace(0.5, max_val, num_classes)
        
        # Using a 0.8 multiplier creates a 'sweet spot' of overlap
        self.sigma = (self.centers[1] - self.centers[0]) * 0.8 if num_classes > 1 else 2.0

    def gaussian(self, x, c):
        """Calculate Gaussian membership value."""
        return np.exp(-((x - c) ** 2) / (2 * self.sigma ** 2))

    def get_fuzzy_tensor(self, matrix):
        """Generate 3D NumPy array: (Classes, Users, Games)."""
        sanitized = np.nan_to_num(matrix.values, nan=0.0)
        tensor = []
        for c in self.centers:
            tensor.append(self.gaussian(sanitized, c))
        return np.array(tensor)
