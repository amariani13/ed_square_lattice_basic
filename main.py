
# ED for spin 1/2 U(1) QLM on a periodic square lattice

import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp

import time

# Lattice size
Lx = 4
Ly = 4

# Number of sites and links
V = Lx * Ly
L = 2 * V

# NOTE: WE USE np.int64 which is ok for L < 64 meaning V < 32 !
# https://stackoverflow.com/questions/68215238/numpy-256-bit-computing

# Label each site by an integer
# Note: must have x < Lx, y < Ly
def sitelabel(x,y):
    return y * Lx + x

# Invert label to retrieve site
def sitecoord(label):
    x = label % Lx
    y = (label-x)//Lx
    return x,y

# Label each link by an integer
# Note: must have x < Lx, y < Ly, l < 2
# CHECK: is this a smart label?
def linklabel(x,y,l):
    return y * Lx * 2 + x * 2 + l;

# Invert label to retrieve coord
def linkcoord(label):
    l = label % 2
    sitelabel = (label-l) // 2
    x, y = sitecoord(sitelabel)
    return (x,y,l)

# Retrieve plaquette (indexed by a site x,y)
def get_plaquette(config, x, y):
    l1 = linklabel( x,        y,        0)
    l2 = linklabel( (x+1)%Lx, y,        1)
    l3 = linklabel( x,        (y+1)%Ly, 0)
    l4 = linklabel( x,        y,        1)
    
    return np.array([config[l1], config[l2], config[l3], config[l4] ], dtype=int)

# Checks if a plaquette is flippable
def is_flippable(plaq):
    if (np.sum(plaq, dtype=int) != 0): return False
    
    if ( ( plaq[0] == +1 and plaq[1] == +1 and plaq[2] == -1 and plaq[3] == -1 ) or
         ( plaq[0] == -1 and plaq[1] == -1 and plaq[2] == +1 and plaq[3] == +1 ) ):
             return True
    return False

# Flips a plaquette inside config (which is modified)
def flip_plaquette(config, x, y):
    l1 = linklabel( x,        y,        0)
    l2 = linklabel( (x+1)%Lx, y,        1)
    l3 = linklabel( x,        (y+1)%Ly, 0)
    l4 = linklabel( x,        y,        1)
    
    config[l1] *= -1
    config[l2] *= -1
    config[l3] *= -1
    config[l4] *= -1

# A configuration is a size L integer (+-1) numpy array
# We label each configuration uniquely 
# First add 1 and divide by 2 to turn config into array of 0,1
# Then 
def labelf(config):
    return np.sum( 2**np.arange(L, dtype=np.uint64) * ((config+1)/2) , dtype=np.uint64)

# Return configuration from label
def configf(label):
    config = np.zeros(L, dtype=np.int64)
    
    buf = label
    for k in range(0,L):
        ind = int(buf % 2)
        config[k] = 2*ind-1
        buf = (buf-ind) // 2
    return config

# Test if config labelling works
def testlabel():
    for i in range(10):
        config = np.random.randint(0, high=2, size=L) * 2 -1
        label = labelf(config)
        newconfig = configf(label)
        
        if (np.array_equal(config,newconfig)): print("Arrays same")
        else: print("Array different") 
        
    for i in range(10):
        label = np.random.randint(0, high=2**L, dtype=np.int64)
        config = configf(label)
        newlabel = labelf(config)
        
        if ( label == newlabel ): print("Same label")
        else: print(f"Label different: {label}, {newlabel}")
        
##########################################################################
##########################################################################
##########################################################################

def visualize(config):
    plt.figure()
    
    u = 0.1
    
    for sitelabel in range(V):
        x, y = sitecoord(sitelabel)
        
        #############################################################
        # Draw horizontal line and points
        #############################################################
        if(x == Lx-1):
            linestyle = 'dashed'
        else:
            linestyle = 'solid'
        
        plt.scatter(x  , y, color='k')
        plt.scatter(x+1, y, color='k')
        plt.plot([x, x+1], [y, y], color='k', linestyle=linestyle)
        
        # Draw the arrow
        ds = u * config[linklabel(x,y,0)]
        xmid = x + 0.50 + ds/2
        plt.plot([xmid-ds, xmid, xmid-ds, xmid],[y+u, y, y-u, y], color='k')
        
        #############################################################
        # Draw vertical line and points
        #############################################################
        if(y == Ly-1):
            linestyle = 'dashed'
        else:
            linestyle = 'solid'
        
        plt.scatter(x, y+1, color='k')
        plt.scatter(x, y+1, color='k')
        plt.plot([x, x], [y, y+1], color='k', linestyle=linestyle)
        
        # Draw the arrow
        ds = u * config[linklabel(x,y,1)]
        ymid = y + 0.50 + ds/2
        plt.plot([x+u, x, x-u, x], [ymid-ds, ymid, ymid-ds, ymid], color='k')
    
    plt.axis('equal')
    plt.axis('off')
    
    plt.show()
    
##########################################################################
##########################################################################
##########################################################################

def is_gauge_invariant_site(config, x, y):
    # Retrieve links surrounding (x,y):
    link1 = linklabel( x,          y,            0)
    link2 = linklabel( x,          y,            1)
    link3 = linklabel( (x-1) % Lx, y,            0)
    link4 = linklabel( x,          (y-1) % Ly,   1)
    
    return ( config[link1] + config[link2] - config[link3] - config[link4] == 0 )
    
# Maybe can be faster than just labelling and then inverting sites ?
# I think for such a small lattice, there's no point in labelling
def is_gauge_invariant(config):
    for sitelabel in range(V):
        x, y = sitecoord(sitelabel)
        if not is_gauge_invariant_site(config, x,y): return False
    return True

def list_gauge_invariant_states():
    
    start = time.time()
    
    phys = []
    for configlabel in np.arange(2**L, dtype=np.uint64):
        config = configf(configlabel)
        if is_gauge_invariant(config): phys.append(configlabel)
        
    end = time.time()
    
    print(f"Total time taken: {end - start}")
    
    return phys

# Populates the four links attached to (x,y) with values
def populate(config, x, y, values):
    link1 = linklabel( x,          y,            0)
    link2 = linklabel( x,          y,            1)
    link3 = linklabel( (x-1) % Lx, y,            0)
    link4 = linklabel( x,          (y-1) % Ly,   1)
    
    config[link1] = values[0]
    config[link2] = values[1]
    config[link3] = values[2]
    config[link4] = values[3]

# Only works for even V
def gaussind(gausslabel):
    ind = np.zeros(V//2, dtype=int)
    
# Only works for even V
def oddgaussconfig(gausslabel):
    config = np.zeros(L, dtype=int)
        
    gaussok = [ [+1, -1, +1, -1 ],
                [+1, +1, +1, +1 ],
                [-1, -1, -1, -1 ],
                [-1, +1, -1, +1 ],
                [-1, +1, +1, -1 ],
                [+1, -1, -1, +1 ] ]

    # From gausslabel get which gaussok for eachlink

    # Populate config
    
    return config

# Only works for even V
def list_gauge_invariant_states_alt():
    
    start = time.time()
    
    phys = []
    
    for gausslabel in np.arange(6**(V//2), dtype=np.uint64):
        config = oddgaussconfig(gausslabel)
        if is_gauge_invariant(config): phys.append(labelf(config))
    
    end = time.time()
    
    print(f"Total time taken: {end - start}")
    
    return phys


##########################################################################
##########################################################################
##########################################################################

# Checks equality of two sparse arrays efficiently
def are_equal(A,B):
    return (A != B).nnz == 0

# Returns size of sparse matrix
def sparsesize(A):
    return A.data.nbytes + A.indptr.nbytes + A.indices.nbytes

##########################################################################
##########################################################################
##########################################################################

# Generate eigenvalues of RK term
def generate_rk_values(states, values):
    
    # values is assumed to be zero-initialized
    for i, state in enumerate(states):
        config = configf(state)
        for site in range(V):
            x, y = sitecoord(site)
            if (is_flippable(get_plaquette(config, x,y))): values[i] +=1
    
# Make RK term matrix
def compute_rk(states):
    values = np.zeros(len(states), dtype=int)
    
    indices = np.arange( len(states) )
    
    generate_rk_values(states, values)
    
    RK = sp.csr_array((values, (indices, indices)), shape=(len(states), len(states)), dtype=np.int32)
    
    return RK

# Computes plaquette term
def compute_wi(states):
    
    rowinds = []
    colinds = []
    
    for i, state in enumerate(states):
        config = configf(state)
        
        for sitelabel in range(V):
            x, y = sitecoord(sitelabel)
            
            # If plaquette is flippable, make a matrix element between
            # state and flipped state
            if ( is_flippable(get_plaquette(config,x,y))):
                rowinds.append(i)
                # copy the configuration, flip plaquette,
                # add its index in states to indices
                newconfig = np.copy(config)
                flip_plaquette(newconfig, x, y)
                colinds.append(states.index( labelf(newconfig) ))
                
    WI = sp.csr_array((np.ones(len(rowinds), dtype=np.int32), (rowinds, colinds)), shape=(len(states), len(states)), dtype=np.int32)
    
    return WI
