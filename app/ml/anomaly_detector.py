import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os
from typing import Dict, List, Any, Tuple
import logging

class GPSAnomalyDetector:
    def __init__(self, model_path: str = "app/ml/models"):
        self.model_path = model_path
        self.model = None
        self.scaler = None
        self.feature_names = [
            'avg_speed', 'max_speed', 'speed_variance', 
            'stop_duration', 'heading_changes', 'total_distance',
            'max_dist_to_route', 'off_route_percentage'
        ]
        self.is_trained = False
        
        # Create model directory
        os.makedirs(model_path, exist_ok=True)
        
        # Try to load existing model
        self.load_model()
    
    def prepare_features(self, gps_features: Dict[str, Any]) -> np.ndarray:
        """Convert GPS features dict to ML feature array"""
        feature_values = []
        
        for feature_name in self.feature_names:
            value = gps_features.get(feature_name, 0.0)
            feature_values.append(float(value))
        
        return np.array(feature_values).reshape(1, -1)
    
    def generate_synthetic_training_data(self, n_samples: int = 1000) -> Tuple[pd.DataFrame, np.ndarray]:
        """Generate synthetic GPS feature data for training"""
        np.random.seed(42)
        
        # Normal behavior patterns
        normal_samples = int(n_samples * 0.8)
        
        # Normal walking/trekking patterns
        normal_data = {
            'avg_speed': np.random.normal(1.5, 0.5, normal_samples),  # 1.5 m/s avg walking
            'max_speed': np.random.normal(2.5, 0.8, normal_samples),  # 2.5 m/s max walking
            'speed_variance': np.random.exponential(0.5, normal_samples),
            'stop_duration': np.random.exponential(2.0, normal_samples),  # Short stops
            'heading_changes': np.random.exponential(30.0, normal_samples),
            'total_distance': np.random.normal(100, 30, normal_samples),
            'max_dist_to_route': np.random.exponential(20, normal_samples),  # Close to route
            'off_route_percentage': np.random.beta(1, 9, normal_samples)  # Mostly on route
        }
        
        # Anomalous patterns (20% of data)
        anomaly_samples = n_samples - normal_samples
        
        # Various anomaly types
        anomaly_data = {
            'avg_speed': np.concatenate([
                np.random.normal(8.0, 2.0, anomaly_samples//3),    # Too fast
                np.random.normal(0.1, 0.05, anomaly_samples//3),  # Too slow/stopped
                np.random.normal(1.5, 0.5, anomaly_samples - 2*(anomaly_samples//3))
            ]),
            'max_speed': np.concatenate([
                np.random.normal(15.0, 3.0, anomaly_samples//3),   # Very fast
                np.random.normal(0.2, 0.1, anomaly_samples//3),   # Barely moving
                np.random.normal(2.5, 0.8, anomaly_samples - 2*(anomaly_samples//3))
            ]),
            'speed_variance': np.concatenate([
                np.random.exponential(3.0, anomaly_samples//2),    # High variance
                np.random.exponential(0.1, anomaly_samples - anomaly_samples//2)  # Low variance
            ]),
            'stop_duration': np.concatenate([
                np.random.normal(25.0, 5.0, anomaly_samples//2),  # Long stops
                np.random.exponential(1.0, anomaly_samples - anomaly_samples//2)
            ]),
            'heading_changes': np.random.exponential(100.0, anomaly_samples),  # Erratic movement
            'total_distance': np.random.normal(100, 30, anomaly_samples),
            'max_dist_to_route': np.concatenate([
                np.random.normal(200, 50, anomaly_samples//2),     # Far from route
                np.random.exponential(20, anomaly_samples - anomaly_samples//2)
            ]),
            'off_route_percentage': np.concatenate([
                np.random.beta(5, 3, anomaly_samples//2),          # Mostly off-route
                np.random.beta(1, 9, anomaly_samples - anomaly_samples//2)
            ])
        }
        
        # Combine normal and anomaly data
        all_data = {}
        for feature in self.feature_names:
            all_data[feature] = np.concatenate([normal_data[feature], anomaly_data[feature]])
        
        # Create labels (0 = normal, 1 = anomaly)
        labels = np.concatenate([np.zeros(normal_samples), np.ones(anomaly_samples)])
        
        # Shuffle data
        indices = np.random.permutation(n_samples)
        for feature in all_data:
            all_data[feature] = all_data[feature][indices]
        labels = labels[indices]
        
        df = pd.DataFrame(all_data)
        return df, labels
    
    def train(self, contamination: float = 0.1) -> Dict[str, Any]:
        """Train the anomaly detection model"""
        logging.info("Generating synthetic training data...")
        
        # Generate synthetic data
        X_train, y_true = self.generate_synthetic_training_data(1000)
        
        # Initialize and fit scaler
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X_train)
        
        # Train Isolation Forest
        self.model = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=100
        )
        
        # Fit on scaled features
        self.model.fit(X_scaled)
        
        # Evaluate on training data
        predictions = self.model.predict(X_scaled)
        scores = self.model.decision_function(X_scaled)
        
        # Convert predictions (-1, 1) to (1, 0) for anomaly labels
        pred_labels = (predictions == -1).astype(int)
        
        # Calculate metrics
        from sklearn.metrics import classification_report, roc_auc_score
        
        try:
            auc = roc_auc_score(y_true, -scores)  # Negative scores for AUC
        except:
            auc = 0.5
        
        metrics = {
            "auc_score": float(auc),
            "contamination": contamination,
            "n_samples": len(X_train),
            "feature_names": self.feature_names
        }
        
        self.is_trained = True
        
        # Save model
        self.save_model()
        
        logging.info(f"Model trained successfully. AUC: {auc:.3f}")
        return metrics
    
    def predict_anomaly_score(self, gps_features: Dict[str, Any]) -> float:
        """Predict anomaly score for GPS features (0-1 scale)"""
        if not self.is_trained or self.model is None:
            logging.warning("Model not trained, using fallback scoring")
            return self._fallback_scoring(gps_features)
        
        try:
            # Prepare features
            X = self.prepare_features(gps_features)
            
            # Scale features
            X_scaled = self.scaler.transform(X)
            
            # Get anomaly score
            score = self.model.decision_function(X_scaled)[0]
            
            # Convert to 0-1 probability (lower score = more anomalous)
            # decision_function returns values roughly in [-1, 1] range
            normalized_score = max(0.0, min(1.0, (1 - score) / 2))
            
            return float(normalized_score)
        
        except Exception as e:
            logging.error(f"ML prediction failed: {e}, using fallback")
            return self._fallback_scoring(gps_features)
    
    def _fallback_scoring(self, features: Dict[str, Any]) -> float:
        """Fallback rule-based scoring if ML fails"""
        score = 0.0
        
        # Simple rule-based anomaly scoring
        if features.get('max_speed', 0) > 5.0:  # 18 km/h
            score += 0.3
        
        if features.get('stop_duration', 0) > 20:  # 20 minutes
            score += 0.4
            
        if features.get('max_dist_to_route', 0) > 150:  # 150 meters
            score += 0.3
        
        return min(score, 1.0)
    
    def save_model(self):
        """Save trained model and scaler"""
        if self.model and self.scaler:
            model_file = os.path.join(self.model_path, "isolation_forest.pkl")
            scaler_file = os.path.join(self.model_path, "scaler.pkl")
            
            joblib.dump(self.model, model_file)
            joblib.dump(self.scaler, scaler_file)
            
            logging.info(f"Model saved to {model_file}")
    
    def load_model(self):
        """Load trained model and scaler"""
        model_file = os.path.join(self.model_path, "isolation_forest.pkl")
        scaler_file = os.path.join(self.model_path, "scaler.pkl")
        
        if os.path.exists(model_file) and os.path.exists(scaler_file):
            try:
                self.model = joblib.load(model_file)
                self.scaler = joblib.load(scaler_file)
                self.is_trained = True
                logging.info("Model loaded successfully")
            except Exception as e:
                logging.error(f"Failed to load model: {e}")
                self.is_trained = False
