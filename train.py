# Team 5: Ismail Gargouri, Meisam Shayeghmoradi, William Valentine
# Class Name: DATA 527 - Predictive Modeling
# Term: Spring 2025
# Deadline: 05/08/2025 - 11:59 PM
 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import random
import argparse
import os
 
# -------------------------------
# Command-line arguments
# -------------------------------
parser = argparse.ArgumentParser(description="Train a neural network to predict a specified target.")
parser.add_argument('--target', type=str, default='pitch', help='Target variable to predict.')
parser.add_argument('--learning_rate', type=float, default=0.01, help='Learning rate for the neural network.')
parser.add_argument('--iterations', type=int, default=300, help='Number of iterations (epochs) for training.')
parser.add_argument('--training_type', type=str, default='batch', choices=['batch', 'stochastic'], help='Training type.')
parser.add_argument('--activation', type=str, default='relu', choices=['relu', 'sigmoid', 'tanh'], help='Activation function.')
parser.add_argument('--tune', action='store_true', help='Enable hyperparameter tuning.')
parser.add_argument('--trials', type=int, default=5, help='Number of hyperparameter tuning trials.')
parser.add_argument('--hidden1', type=int, default=64, help='Number of neurons in the first hidden layer.')
parser.add_argument('--hidden2', type=int, default=64, help='Number of neurons in the second hidden layer.')
args = parser.parse_args()
 
# -------------------------------
# Load and preprocess data
# -------------------------------
try:
    df = pd.read_csv("input_fl_12477", sep=" ")
except FileNotFoundError:
    print("Error: The dataset file 'input_fl_12477' was not found. Please ensure it's in the current directory.")
    exit()
 
drop_columns = ['id', 'flight', 'latitude', 'longitude']
df.drop(columns=[col for col in drop_columns if col in df.columns], inplace=True)
df.dropna(inplace=True)
 
if args.target not in df.columns:
    print(f"Error: Target '{args.target}' not found in the dataset columns: {df.columns.tolist()}")
    exit()
 
target_col_name = args.target # Renamed to avoid conflict with target variable in global scope if any
X = df.drop(columns=[target_col_name])
y = df[target_col_name].values.reshape(-1, 1)
 
# Drop near-constant columns
X = X.loc[:, X.std() > 1e-6]
 
# Normalize
epsilon = 1e-8
X_mean, X_std = X.mean(), X.std()
y_mean, y_std = y.mean(), y.std()
X_scaled = (X - X_mean) / (X_std + epsilon)
y_scaled = (y - y_mean) / (y_std + epsilon)
 
# Split data
split_index = int(0.8 * len(X_scaled))
X_train = X_scaled.iloc[:split_index].values
X_test = X_scaled.iloc[split_index:].values
y_train = y_scaled[:split_index]
y_test = y_scaled[split_index:]
 
# -------------------------------
# Activation functions
# -------------------------------
def relu(x): return np.maximum(0, x)
def relu_deriv(x): return (x > 0).astype(float)
def sigmoid(x): return 1 / (1 + np.exp(-np.clip(x, -500, 500))) # Added clip for stability
def sigmoid_deriv(x): sx = sigmoid(x); return sx * (1 - sx)
def tanh(x): return np.tanh(x)
def tanh_deriv(x): tx = np.tanh(x); return 1 - tx ** 2
 
activations = {
    'relu': (relu, relu_deriv),
    'sigmoid': (sigmoid, sigmoid_deriv),
    'tanh': (tanh, tanh_deriv)
}
 
# -------------------------------
# Neural Network class
# -------------------------------
class FeedForwardNN:
    def __init__(self, input_size, hidden1, hidden2, output_size, lr, activation_name): # Renamed activation to activation_name
        self.lr = lr
        self.act, self.act_deriv = activations[activation_name] # Use activation_name
        # He initialization
        self.w1 = np.random.randn(input_size, hidden1) * np.sqrt(2. / input_size)
        self.b1 = np.zeros((1, hidden1))
        self.w2 = np.random.randn(hidden1, hidden2) * np.sqrt(2. / hidden1)
        self.b2 = np.zeros((1, hidden2))
        self.w3 = np.random.randn(hidden2, output_size) * np.sqrt(2. / hidden2)
        self.b3 = np.zeros((1, output_size))
 
    def forward(self, x_input): # Renamed x to x_input
        self.z1 = x_input @ self.w1 + self.b1
        self.a1 = self.act(self.z1)
        self.z2 = self.a1 @ self.w2 + self.b2
        self.a2 = self.act(self.z2)
        self.z3 = self.a2 @ self.w3 + self.b3 # Linear output
        return self.z3
 
    def backward(self, x_input, y_true, output_val): # Renamed variables
        m = y_true.shape[0]
        if m == 0: return # Avoid division by zero if batch is empty
 
        dz3 = (output_val - y_true) / m # MSE derivative factor 2/m, but 1/m is common for avg gradient
        dw3 = self.a2.T @ dz3
        db3 = np.sum(dz3, axis=0, keepdims=True)
 
        dz2 = dz3 @ self.w3.T * self.act_deriv(self.z2)
        dw2 = self.a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)
 
        dz1 = dz2 @ self.w2.T * self.act_deriv(self.z1)
        dw1 = x_input.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)
 
        # Apply gradient clipping (element-wise)
        max_grad_val = 1.0 # Changed from norm to element-wise, more aligned with report's description
        dw1 = np.clip(dw1, -max_grad_val, max_grad_val)
        db1 = np.clip(db1, -max_grad_val, max_grad_val)
        dw2 = np.clip(dw2, -max_grad_val, max_grad_val)
        db2 = np.clip(db2, -max_grad_val, max_grad_val)
        dw3 = np.clip(dw3, -max_grad_val, max_grad_val)
        db3 = np.clip(db3, -max_grad_val, max_grad_val)
 
        self.w1 -= self.lr * dw1
        self.b1 -= self.lr * db1
        self.w2 -= self.lr * dw2
        self.b2 -= self.lr * db2
        self.w3 -= self.lr * dw3
        self.b3 -= self.lr * db3
 
    def train(self, x_train_data, y_train_data, training_type, epochs, patience=20): # Renamed variables
        best_loss_val = float('inf')
        best_epoch_num = 0
        epochs_no_improve = 0
        losses_history = []
 
        # For storing best model parameters during this training run
        best_w1, best_b1 = None, None
        best_w2, best_b2 = None, None
        best_w3, best_b3 = None, None
 
        for epoch in range(epochs):
            current_epoch_loss = 0
            if training_type == 'batch':
                output = self.forward(x_train_data)
                current_epoch_loss = np.mean((output - y_train_data) ** 2)
                self.backward(x_train_data, y_train_data, output)
            else: # stochastic
                num_samples = x_train_data.shape[0]
                total_loss_stochastic = 0
                # Shuffle data for stochastic training
                permutation = np.random.permutation(num_samples)
                x_shuffled = x_train_data[permutation]
                y_shuffled = y_train_data[permutation]
 
                for i in range(num_samples):
                    xi = x_shuffled[i:i+1]
                    yi = y_shuffled[i:i+1]
                    output = self.forward(xi)
                    total_loss_stochastic += np.mean((output - yi) ** 2) # Sum of squared errors for each sample
                    self.backward(xi, yi, output)
                current_epoch_loss = total_loss_stochastic / num_samples if num_samples > 0 else 0
 
 
            losses_history.append(current_epoch_loss)
 
            if (epoch + 1) % 10 == 0 or epoch == epochs -1 : # Print every 10 epochs or last epoch
                print(f"Epoch {epoch+1}/{epochs} - Loss: {current_epoch_loss:.6f}")
 
            if current_epoch_loss < best_loss_val:
                best_loss_val = current_epoch_loss
                best_epoch_num = epoch + 1
                epochs_no_improve = 0
                # Save the parameters of this best model observed so far IN THIS TRAINING RUN
                best_w1, best_b1 = self.w1.copy(), self.b1.copy()
                best_w2, best_b2 = self.w2.copy(), self.b2.copy()
                best_w3, best_b3 = self.w3.copy(), self.b3.copy()
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f"Early stopping at epoch {epoch+1} due to no improvement in loss for {patience} epochs.")
                    break
       
        # After training, if best parameters were found, assign them back to the model object
        # This ensures the model object itself reflects its best state from this training run.
        if best_w1 is not None:
            self.w1, self.b1 = best_w1, best_b1
            self.w2, self.b2 = best_w2, best_b2
            self.w3, self.b3 = best_w3, best_b3
       
        return losses_history, best_epoch_num # best_epoch_num is where best_loss_val occurred
 
    def predict(self, x_data): # Renamed x to x_data
        return self.forward(x_data)
 
# -------------------------------
# Determine parameters for final model
# -------------------------------
tuning_results_list = [] # Changed from 'results' to avoid potential global/local scope confusion
 
final_params = {
    'lr': args.learning_rate,
    'hidden1': args.hidden1,
    'hidden2': args.hidden2,
    'activation': args.activation,
    'training_type': args.training_type,
    'max_epochs': args.iterations
}
 
if args.tune:
    print("\n--- Hyperparameter Tuning Enabled ---")
    learning_rates_options = [0.001, 0.005, 0.01, 0.05]
    # hidden_options will be taken from args.hidden1, args.hidden2 as per original logic
    activation_options = ['relu', 'sigmoid', 'tanh']
    training_type_options = ['batch', 'stochastic']
    num_trials = args.trials
 
    for trial_num in tqdm(range(num_trials), desc="Hyperparameter Tuning", ncols=100):
        lr_choice = random.choice(learning_rates_options)
        # Hidden layer sizes are fixed from args for tuning trials as per original logic and report
        h1_choice = args.hidden1
        h2_choice = args.hidden2
        act_choice = random.choice(activation_options)
        tt_choice = random.choice(training_type_options)
        # Max epochs for each trial is from args.iterations
       
        print(f"\nTrial {trial_num + 1}/{num_trials}: LR={lr_choice}, H1={h1_choice}, H2={h2_choice}, Act={act_choice}, Type={tt_choice}, MaxEpochs={args.iterations}")
 
        trial_model = FeedForwardNN(X_train.shape[1], h1_choice, h2_choice, 1, lr_choice, act_choice)
        trial_losses, trial_best_epoch = trial_model.train(X_train, y_train, tt_choice, args.iterations)
       
        trial_final_train_loss = trial_losses[-1] if trial_losses else float('inf')
        trial_best_train_loss = min(trial_losses) if trial_losses else float('inf') # Loss at best_epoch
 
        tuning_results_list.append({
            'trial': trial_num + 1,
            'lr': lr_choice,
            'hidden1': h1_choice,
            'hidden2': h2_choice,
            'activation': act_choice,
            'training_type': tt_choice,
            'epochs_run': len(trial_losses),
            'best_epoch_at': trial_best_epoch, # Epoch where best loss occurred
            'best_train_loss': trial_best_train_loss, # Actual best loss value
            'final_train_loss': trial_final_train_loss # Loss at the end of training for this trial
        })
 
        # Log for each tuning trial
        trial_log_filename = f"NNTraining_Trial{trial_num+1}_Iter{args.iterations}_LR{lr_choice}.log"
        with open(trial_log_filename, 'w') as f:
            f.write(f"Trial Parameters: LR={lr_choice}, H1={h1_choice}, H2={h2_choice}, Act={act_choice}, Type={tt_choice}\n\n")
            for ep_idx, loss_val in enumerate(trial_losses):
                f.write(f"Epoch {ep_idx+1}: MSE {loss_val:.6f}\n")
            f.write(f"\nBest Epoch during this trial: {trial_best_epoch}, Best Training MSE: {trial_best_train_loss:.6f}\n")
            f.write(f"Training completed after {len(trial_losses)} epochs with final MSE: {trial_final_train_loss:.6f}\n")
 
 
    if tuning_results_list:
        results_df = pd.DataFrame(tuning_results_list)
        results_df.to_csv("Tuning_Results.csv", index=False)
       
        # Select best trial based on 'best_train_loss'
        best_trial_config = results_df.loc[results_df['best_train_loss'].idxmin()]
        print(f"\n--- Best Trial Parameters from Tuning (based on best_train_loss) ---:\n{best_trial_config}")
       
        # Update final_params with the best trial configuration
        final_params['lr'] = best_trial_config['lr']
        final_params['hidden1'] = int(best_trial_config['hidden1'])
        final_params['hidden2'] = int(best_trial_config['hidden2'])
        final_params['activation'] = best_trial_config['activation']
        final_params['training_type'] = best_trial_config['training_type']
        # final_params['max_epochs'] remains args.iterations for retraining the best model
    else:
        print("\nHyperparameter tuning enabled but no trials were run or no results. Using command-line/default parameters for final model.")
 
# -------------------------------
# Final model training and testing
# -------------------------------
print("\n--- Training Final Model ---")
print(f"Using Parameters: Target={target_col_name}, LR={final_params['lr']:.4f}, Max Epochs={final_params['max_epochs']}, "
      f"Activation={final_params['activation']}, Training Type={final_params['training_type']}, "
      f"Hidden1={final_params['hidden1']}, Hidden2={final_params['hidden2']}")
 
model = FeedForwardNN(X_train.shape[1],
                      final_params['hidden1'],
                      final_params['hidden2'],
                      1,
                      final_params['lr'],
                      final_params['activation'])
 
final_losses, final_best_epoch = model.train(X_train, y_train,
                                             final_params['training_type'],
                                             final_params['max_epochs'])
 
final_best_train_mse = min(final_losses) if final_losses else float('inf')
final_epochs_ran = len(final_losses)
 
# Log for the final model
final_log_filename = f"NNTraining[Iter{final_params['max_epochs']}][LR{final_params['lr']:.4f}]MSE.log" # More descriptive name
with open(final_log_filename, 'w') as f:
    f.write(f"Final Model Parameters: Target={target_col_name}, LR={final_params['lr']:.4f}, Max Epochs={final_params['max_epochs']}, "
            f"Activation={final_params['activation']}, Training Type={final_params['training_type']}, "
            f"Hidden1={final_params['hidden1']}, Hidden2={final_params['hidden2']}\n\n")
    for ep_idx, loss_val in enumerate(final_losses):
        f.write(f"Epoch {ep_idx+1}: Training MSE {loss_val:.6f}\n")
    f.write(f"\nBest Epoch for this model: {final_best_epoch}, Best Training MSE: {final_best_train_mse:.6f}\n")
    f.write(f"Training completed after {final_epochs_ran} epochs.\n")
 
    # Evaluate on test set and add to this log
    y_pred_test_scaled = model.predict(X_test)
    test_mse_scaled = np.mean((y_pred_test_scaled - y_test) ** 2)
    f.write(f"\nTest Set MSE (scaled): {test_mse_scaled:.6f}\n")
   
    y_pred_test_rescaled = y_pred_test_scaled * y_std + y_mean # y_std and y_mean might be arrays if y had multiple columns initially
    y_test_rescaled = y_test * y_std + y_mean
    test_mse_rescaled = np.mean((y_pred_test_rescaled - y_test_rescaled) ** 2)
    f.write(f"Test Set MSE (rescaled): {test_mse_rescaled:.6f}\n")
 
 
# Save the final best model parameters (weights and biases)
# These are from the 'model' object, which now reflects its best state from the final training run.
np.savez("NNModelParameters.npz",
         w1=model.w1, b1=model.b1,
         w2=model.w2, b2=model.b2,
         w3=model.w3, b3=model.b3,
         X_mean=X_mean.values, X_std=X_std.values, # Save scaling parameters for features
         y_mean=y_mean, y_std=y_std,           # Save scaling parameters for target
         input_columns=X.columns.tolist()      # Save input feature names/order
        )
print(f"\nFinal model parameters saved to NNModelParameters.npz")
print(f"Final model training MSE at best epoch ({final_best_epoch}): {final_best_train_mse:.6f}")
print(f"Final model Test MSE (scaled): {test_mse_scaled:.6f}")
print(f"Final model Test MSE (rescaled): {test_mse_rescaled:.6f}")
 
 
# Plot loss curve for the final model
plt.figure(figsize=(10, 6))
plt.plot(final_losses, label=f"Training Loss (Best MSE: {final_best_train_mse:.4f})")
plt.title(f"Final Model: Loss over Epochs\nLR={final_params['lr']:.3f}, Act={final_params['activation']}, Type={final_params['training_type']}, H1={final_params['hidden1']}, H2={final_params['hidden2']}")
plt.xlabel("Epochs")
plt.ylabel("Mean Squared Error (MSE)")
plt.legend()
plt.grid(True)
plt.savefig("Cost_Function_Plot.png")
# plt.show() # Optional: uncomment to display plot interactively
 
# Plot Predicted vs Actual for the final model on the test set
plt.figure(figsize=(10, 6))
plt.scatter(y_test_rescaled, y_pred_test_rescaled, alpha=0.6, label="Predicted vs Actual")
plt.plot([min(y_test_rescaled.min(), y_pred_test_rescaled.min()), max(y_test_rescaled.max(), y_pred_test_rescaled.max())],
         [min(y_test_rescaled.min(), y_pred_test_rescaled.min()), max(y_test_rescaled.max(), y_pred_test_rescaled.max())],
         color='red', linestyle='--', label="Ideal y=x Line")
plt.title(f"Final Model: Predicted vs Actual for '{target_col_name}' (Test Set)\nTest MSE (rescaled): {test_mse_rescaled:.4f}")
plt.xlabel("True Values (Rescaled)")
plt.ylabel("Predicted Values (Rescaled)")
plt.legend()
plt.grid(True)
plt.savefig("Actual_Vs_Predicted.png")
# plt.show() # Optional: uncomment to display plot interactively
 
# Save final predictions to CSV
final_predictions_df = pd.DataFrame({
    'True Values (Rescaled)': y_test_rescaled.flatten(),
    'Predicted Values (Rescaled)': y_pred_test_rescaled.flatten()
})
final_predictions_df.to_csv("Sample_Predictions.csv", index=False)
print(f"Final predictions saved to Sample_Predictions.csv")
 
print("\nScript finished.")