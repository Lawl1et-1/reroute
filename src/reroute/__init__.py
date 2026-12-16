"""Reroute: Evolutionary Minimal-Intervention Repair of damaged neural networks.

Subpackages:
    models   – masked functional MLP, training of the reference network f0
    lesions  – mask-based damage (random, neuron, targeted)
    repair   – repair-method interface + classical baselines (EMIR plugs in here)
    metrics  – accuracy, behaviour/weight/representation distances, CIs
    utils    – configs, seeding, data
"""

__version__ = "0.1.0"
