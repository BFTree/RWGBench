import re
import numpy as np
from typing import Dict, List
from scipy.spatial.distance import jensenshannon


class StructureMetrics:

    def __init__(self):
        self.background_keywords = [
            'proposed', 'introduced', 'presented', 'developed', 'demonstrated',
            'showed', 'found', 'reported', 'studied', 'investigated', 'examined',
            'analyzed', 'explored', 'described', 'established', 'applied'
        ]
        self.gap_keywords = [
            'however', 'limitation', 'challenge', 'problem', 'difficult',
            'lacking', 'insufficient', 'gap', 'missing', 'overlook', 'neglect',
            'fail', 'unable', 'weakness', 'shortcoming', 'drawback'
        ]
        self.positioning_keywords = [
            'in contrast', 'unlike', 'different from', 'compared to', 'whereas',
            'our approach', 'our method', 'we propose', 'we introduce', 'our work',
            'in this paper', 'this paper', 'novel', 'new', 'improve'
        ]

    def _get_discourse_distribution(self, text: str) -> np.ndarray:
        text_lower = text.lower()
        counts = np.array([
            sum(text_lower.count(k) for k in self.background_keywords),
            sum(text_lower.count(k) for k in self.gap_keywords),
            sum(text_lower.count(k) for k in self.positioning_keywords),
        ], dtype=float) + 1.0  # smoothing
        return counts / counts.sum()

    def compute_pss(self, generated_text: str, reference_text: str) -> float:
        """PSS: 1 - JSD between discourse role distributions of generated and reference text."""
        gen_dist = self._get_discourse_distribution(generated_text)
        ref_dist = self._get_discourse_distribution(reference_text)
        return float(1.0 - jensenshannon(gen_dist, ref_dist))
