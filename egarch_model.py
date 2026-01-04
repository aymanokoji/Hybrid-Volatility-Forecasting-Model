import torch
import torch.optim as optim
import numpy as np

class EgarchModel:
    def __init__(self, lr=0.01, epochs=400):
        self.lr = lr
        self.epochs = epochs
        
        # --- A. defining parameters  ---
        # requires_grad=True 
        self.omega = torch.tensor(-0.1, requires_grad=True) # constant
        self.beta  = torch.tensor(0.95, requires_grad=True) # memory
        self.alpha = torch.tensor(0.1,  requires_grad=True) # intraday impact
        self.theta = torch.tensor(-0.1, requires_grad=True) # asymetry 
        self.gamma = torch.tensor(0.1,  requires_grad=True) # vix impact
        
        # grouping parameters for the optimizer
        self.params = [self.omega, self.beta, self.alpha, self.theta, self.gamma]
        self.optimizer = optim.Adam(self.params, lr=self.lr)

    def calculate_variance(self, gk, vix, sign):
        """Variance calculation loop"""
        log_sigma2 = []
        curr = torch.mean(gk)
        log_sigma2.append(curr)
        
        for t in range(1, len(gk)):
            prev = log_sigma2[-1]
            
            nxt = self.omega + \
                  self.beta * prev + \
                  self.alpha * gk[t-1] + \
                  self.theta * sign[t-1] * gk[t-1] + \
                  self.gamma * vix[t-1]
            
            log_sigma2.append(nxt)
        
        return torch.stack(log_sigma2)

    def fit(self, gk_tensor, vix_tensor, sign_tensor, returns_tensor):
        print("\n=== STEP 1 : TRAINING EGARCH (PYTORCH) ===")
        
        # --- C. Trainingloop
        for i in range(self.epochs):
            self.optimizer.zero_grad() # Reset des gradients
            
            log_variance_pred = self.calculate_variance(gk_tensor, vix_tensor, sign_tensor)
            variance_pred = torch.exp(log_variance_pred) # On repasse en échelle réelle
            
            # 2. Loss : Log-Likelihood
            # gaussian formula of log likelihood, we use the mean of the observation rather than the sum 
            # for stability (so that the model doesn't diverge)
            loss = 0.5 * (log_variance_pred + (returns_tensor**2 / variance_pred)).mean()
            
            # 3. Backward : gradient calculation through the chain rules
            '''after line 115, we have our gradient for each parameter.'''
            loss.backward()
            
            # gradient descent: omega_old = omega_new - Learning Rate * Gradient
            # Adam rather than stochastic gradient descent : Adam remembers the direction of its steps, 
            # and adds momentum to avoid the gradient getting stucked
            self.optimizer.step()
            
            if i % 100 == 0:
                print(f"Epoch {i}: Loss = {loss.item():.5f}")

    def predict(self, gk_tensor, vix_tensor, sign_tensor):
        # --- D. BASE PREDICTION GENERATION ---
        with torch.no_grad(): # we stop calculating gradient for the inference
            log_var_final = self.calculate_variance(gk_tensor, vix_tensor, sign_tensor)
            # sqroot for volatility
            pred_base = torch.sqrt(torch.exp(log_var_final)).numpy()
        return pred_base

    def predict_next_day(self, last_gk, last_vix, last_sign, last_log_var):
        # Manual formula for 1-step ahead
        next_log_var = self.omega + \
                       self.beta * last_log_var + \
                       self.alpha * last_gk + \
                       self.theta * last_sign * last_gk + \
                       self.gamma * last_vix
        
        return torch.sqrt(torch.exp(next_log_var)).item()