
""""
AO-ADMM Dictionary Learning  –  Section V.C.
==============================================================
Huang, Sidiropoulos & Liavas, "A Flexible and Efficient
Algorithmic Framework for Constrained Matrix and Tensor
Factorization" (arXiv:1506.04209v2).

Replicate the results from the session V.C on MNIST dataset:

1. Function for Proximity operators wit nonnegative constraints
2. Function to normalize the norm of D: ||d_i||_2 <= 1 for all i = 1,..., k
3. Function ADMM sub-leastquares problem (Algorithm 1) for inner loop
4. Function OA ADMM for dictionary learning for outer loop
5. Function to load and normalize dataset reproducible (MNIST dataset)
6. Main function returns timing of the process, 
   the average numbe of atoms in the training,
   and 100 images of trained dictionary

The paper mentioned the overcomplete case (m<<k), however, 
we do not include it in the code,as 
our application on the dataset, m > k. 
"""
# import libraries
import numpy as np 
import scipy.linalg 
import time
import os
from sklearn.datasets import fetch_openml

# --------------------------------------------------------------
#  Column  normalization 
# --------------------------------------------------------------
def normalize_cols(D):
    """
    normalize columns of D
    Input
    ----------
    D       : (m,k) matrix
    esp     : epsilon for numerical stability

    Output
    ----------
    D  : (m,k) normalized matrix
    """
    
    col_norms = np.linalg.norm(D, axis = 0, keepdims = True)
    col_norms[col_norms == 0] = 1 
    return D / col_norms

# --------------------------------------------------------------
#  Proximity operators
# --------------------------------------------------------------

def prox_nn_l1(H_bar,lambda_val, rho):
  """"
    For ADMM algorithm, dictionary learning: Updating S n ADMM (known as S^T = H in algirthm 1)
    r(H) = lamdba * ||H||_1; 

    H is updated by argmin_H r(H) + rho/2 ||H - H_bar||_F^2
    
    This can be solve elementwise, the popular solution is:
     h_{ij} = sign(h_bar_{ij})* max(0,|h_bar_{ij}|- lambda/rho)
    As mentioned in the paper,non-negative constraints are imposed on S (and D)
    (for the image datasets in dictionary learning)
    
   """
  return np.maximum(0.0,H_bar -lambda_val/rho)


def prox_nn_colnorm(H_bar):
  """
    For ADMM algorithm, dictionary learning: Updating D n ADMM (known as H in algirthm 1)
    r(H) = indicator( ||d_i||_2 <= 1  for all i ), means 
    r(H) = 0 when ||d_i||_2 <= 1  for all i, and +infinity otherwise.
    
    
    In the D-update the ADMM variable layout is:
        Y.T  ≈  S.T · D.T     =>   W = S.T,  H = D   (m x k)
    so  H  has shape  (m, k),  and the *columns* of H are the
    dictionary atoms d_i (which are the columns of D).  
    
    From step 8, the updated H is the solution to the optimization problem
    min_{H : ||h_i||_2 <=1, and h_ij>=0} 1/2||H - H_bar||_F^2
    The feasible set is a convex set, KKT conditions are applicable.
    As the cost funciton is a form of Frobenius norm, then we can separate the problem
    into each column.
    min_{H : ||h_i||_2 <=1, and h_ij>=0} 1/2||h_i - h_bar_i||_2^2

    The solution to the problem is : H^* = max(0,H_bar)/ max(1,||H_bar^+||_2)
  
  """
  H_new = np.maximum(0, H_bar)
  col_norm= np.linalg.norm(H_new,axis=0, keepdims= True)
  col_norm= np.maximum(col_norm,1.0)
  H_new = H_new / col_norm
  return H_new

# --------------------------------------------------------------
#  Inner ADMM for the least-squares sub-problem  (Algorithm 1)
# --------------------------------------------------------------

def ADMM_ls_subproblem(Y,W,H_init,U_init,prox_func, 
                        max_inner = 20, eps = 0.001):
  """
  Solve min_{H} 1/2 || Y - W H^T ||_F^2 + r(H) 
  Y: (m,n); W: (m,k); H: (n,k); U: (n,k)

  Parameters:
  -----------
      Y: (m,n) data matrix
      W: (m,k) fixed factor
      H_init: (n,k) initial guess
      U_init: (n,k) initial guess
      prox_func: callable function (H_bar, rho) to update H_new as in step 8, algorithm 1
      max_inner: maximum number of inner iterations
      eps: tolerance for convergence

    Returns:
    --------
      H: (n,k)
      U: (n,k)
  """

  k = H_init.shape[1]
  m = W.shape[0]

  H = H_init.copy()
  U = U_init.copy()


  #rho = trace(WˆT W)
  gram_trace = np.einsum('ij,ij->',W,W)  # trace of G = W.T W 
  rho = gram_trace/k


  # Cache Cholesky of  (W^T W + ρI)   –   size k × k
  G = W.T@W
  L = scipy.linalg.cho_factor(G+ rho*np.eye(k))
  F = W.T@Y 

  # loop inside algorithm 1, updating H and U  (line 6-10)
  for _ in range(max_inner):
    H_tilde = scipy.linalg.cho_solve(L,F+ rho*(H+U).T)
    
    H_new = prox_func(H_tilde.T - U, rho)

    # dual update
    U = U + H_new - H_tilde.T

    #convergence check
    r = np.linalg.norm(H_new - H_tilde.T)**2/(np.linalg.norm(H_new)**2 + 1e-12)
    s = np.linalg.norm(H - H_new)**2/(np.linalg.norm(U)**2+1e-12)

    H = H_new

    if r < eps and s < eps:
      break

  return H, U



#---------------------------------------------------------------
# Outer loop: AO for dictionary learning 
#---------------------------------------------------------------

def AO_admm_DL(Y, k, lambda_val, 
                num_iters = 100, seed = 20,
                max_inner = 20, eps_inner = 0.01):

    # esp_inner = 0.01 as in session V 

    """
    Problem: 
       min_{D,S} 1/2 || Y- DS||_F^2 + lamdba_val*||S||_1 
    s.t.  ||d_i||_2 <= 1 for all i = 1,..., k
           S >= 0, D >= 0

    Parameters: 
    Y.       : data matrix (m,n) with m<< n (e.g. 784 x 10000)
    k.        : number of dictionary atoms  
    lambda_val : l1 - log penalty for sparsity, 0.5 
    num_iters  : number of outer AO iterations
    seed.      : set random seed for reproducibility

    # inner loop parameters: 
    
    max_inner  : max number of ADMM iterations 
    eps_inner  : ADMM convergance tolerance

    """

    m,n = Y.shape
    rng = np.random.default_rng(seed=seed)

    # ---- Initialization ------------------------------------------------
    # D : pick k random data columns and normalise them

    col_idx = rng.choice(n,size = k, replace = False)
    D = Y[:, col_idx].copy()
    # normalize norm 2 columns of D
    D = normalize_cols(D)

    # S initalized at zeros
    S= np.zeros((k,n))

    # Dual variables 
    U_S = np.zeros((n,k))        # U_S: has the size of H, updating, H = S^T, (n,k)
    U_D = np.zeros((m,k))         # U_D: has the size of H, updating, H = D (m,k)

    print(f"AO-ADMM DL  m={m}  n={n}  k={k}  λ={lambda_val}  "
          f"iters={num_iters}  max_inner={max_inner}")

    t0 =time.time()

    # outter loop
    for it in range(num_iters):
   #-----Update S - sparse coding ---------------------------- 
   # Sub-problem: Min_{S.T>=0} 1/2|| Y - D(S.T).T ||_F^2 + lambda_val*||S.T||_1
   # W = D (mxk) is fixed given, H = S.T (kxn) 

        def prox_S(H_bar, rho):
            return prox_nn_l1(H_bar, lambda_val, rho)

        S_T, U_S = ADMM_ls_subproblem (
            Y, D, S.T, U_S,prox_S,
            max_inner = max_inner, eps = eps_inner)
        S = S_T.T    


        #------ Update D - dictionary update ----------------------------
        # subproblem: min_D 1/2 ||Y.T - S.T D.T||_F^2  + r(D)
        # W = S.T fixed (nxk), H = D (mxk)

        def prox_D(H_bar,rho):
            return prox_nn_colnorm(H_bar)

        D, U_D = ADMM_ls_subproblem(
            Y.T, S.T, D, U_D, prox_D,
            max_inner = max_inner, eps = eps_inner)

    # ----- logging -----------------------------------------
        if (it + 1) % 10 == 0 or it == 0:
            residual = np.linalg.norm(Y - D @ S, 'fro')
            energy   = 1.0 - (residual**2) / (np.linalg.norm(Y, 'fro')**2)
            nnz_per  = np.count_nonzero(S, axis=0).mean()
            print(f"  iter {it+1:3d}  |  ||Y-DS||_F = {residual:.1f}  "
                  f"energy = {energy*100:.1f}%  "
                  f"avg atoms/img = {nnz_per:.1f}  "
                  f"[{time.time()-t0:.1f}s]")

    print(f"Done in {time.time()-t0:.1f}s")
    return D, S


#---------------------------------------------------------------
# Data loading
#---------------------------------------------------------------

def load_mnist_subset(samples_per_digit = 1000, seed = 20):
    """ Load MNIST digit from scikit-learn, 
        return  Y(mxn) 784x 10 x samples_per_digit = 784x10000, pixel value[0,1]
    """
    X,y = fetch_openml('mnist_784',version= 1,
                        return_X_y= True, as_frame = False) 
    X = X.astype(np.float64)/255.0 
    y = y.astype(np.int64)

    rng = np.random.default_rng(seed=seed)
    parts = []
    for d in range(10):
        idx = np.where(y==d)[0]
        rng.shuffle(idx) 
        parts.append(X[idx[:samples_per_digit]].copy())
    return np.vstack(parts).T                # (784,n)


#----------------------------------------------------------------------------------------
# 4. Main: run the whole algorithm 
#----------------------------------------------------------------------------------------
if __name__ == "__main__":
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    SEED = 20 

    # === 1. Load the data ===
    print("Loading MNIST subset...")
    Y = load_mnist_subset(samples_per_digit = 1000, seed = SEED)

    # === 2. Train the model  ===
    D,S = AO_admm_DL(Y, k = 100, lambda_val = 0.5,
                   num_iters=100, seed=SEED,
                   max_inner=20, eps_inner=0.01)
    
    # === 3.visualization 100 atoms  ===
    fig, axes = plt.subplots (10,10, figsize=(12,12))
    fig.subplots_adjust(wspace = 0.02, hspace = 0.02)


    for i, ax in enumerate(axes.flat): 
      atom = D[:,i].reshape(28,28)

      # Per-atom normalisation 
      vmax = atom.max()
      if vmax > 0 : 
         atom = atom / vmax

      ax.imshow(atom, cmap='gray_r', vmin=0, vmax=1,
                  interpolation='nearest')
      ax.set_xticks([])
      ax.set_yticks([])

os.chdir(os.path.dirname(os.path.abspath(__file__)))  
plt.savefig('./mnist_dictionary_v3.png', dpi=200, bbox_inches='tight',
                pad_inches=0.05)
plt.close()
print("Saved  mnist_dictionary_v3.png")