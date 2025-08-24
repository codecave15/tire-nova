"""
Module for handling data operations, including simulating sensor readings.
"""
import random

def simulate_reading():
    """Generates a single, realistic random sensor reading."""
    return {
        "inside_temp": round(random.uniform(25, 90), 1),
        "outside_temp": round(random.uniform(15, 45), 1),
        "pressure": round(random.uniform(28, 45), 1),
        "vibration": round(random.uniform(0.1, 8.0), 2),
        "speed": round(random.uniform(0, 130) if random.random() > 0.1 else 0, 1) # 10% chance of being stopped
    }