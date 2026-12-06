import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from gillespie import SSA

#################### Simulation settings ####################
N = 1000
tspan = [0, 120]

# Epidemiological parameters
beta = 0.3      # transmission rate
gamma = 1/7     # recovery rate
alfa = 0.5      # progression rate
mu = 0.01       # mortality rate

# Vaccination parameters
v = 10          # single dose vaccination rate
v1 = 7          # first dose vaccination rate
v2 = 5          # second dose vaccination rate
phi = 0.3       # protection after first dose
chi = 0.6       # protection after second dose

#################### Model parameters ####################
sir_params = [beta, gamma, N]
seir_params = [beta, gamma, N, alfa]
seird_params = [beta, gamma, N, alfa, mu]
vacc_params = [beta, gamma, N, alfa, mu, v]
two_dose_params = [beta, gamma, N, alfa, mu, v1, v2, phi, chi]

#################### Inital state ####################
SIRY0 = [N - 5, 5, 0]
SEIRY0 = [N - 5, 0, 5, 0]
SEIRDY0 = [N - 5, 0, 5, 0, 0]
VACCY0 = [N - 5, 0, 5, 0, 0, 0]
two_doseY0 = [N - 5, 0, 5, 0, 0, 0, 0]

#################### Visualisation  ####################

def plot_simulation(t, states, labels, colors, title):
    """
    Visualisation of the population dynamics of an epidemic model.

    Parameters: 
        t: simulation time points
        states: population matrix
        labels: labels for each state
        title: plot title

    """
    plt.figure(figsize=(10, 6))
    for index, label in enumerate(labels):
        plt.plot(
                t,
                states[:, index],
                color=colors[index],
                label=label
                )
    plt.title(title)
    plt.xlabel("Time (days)")
    plt.ylabel("Number of individuals")
    plt.legend()
    plt.tight_layout()
    plt.show()


#################### SIR-model ####################


def sir_ODE(t, Y, parameters):
    """
    Computes the derivatives of the deterministic SIR model.

    Parameters:
        t: current time
        Y: current population state [S, I, R]
        parameters: model parameters [beta, gamma, N]
    
    Returns:
        Array of derivatives [dS/dt, dI/dt, dR/dt]
    """
    s, i, r = Y
    beta, gamma, population = parameters
    Yprim = [-beta*s*(i/population), beta*s*(i/population)-(gamma*i), gamma*i]
    return np.array(Yprim)

# Deterministic simulation
sol = solve_ivp(sir_ODE, tspan, SIRY0, args=(sir_params,))
plot_simulation(
    sol.t,
    sol.y.T,
    labels=["Susceptible", "Infected", "Recovered"],
    colors=["gold", "red", "green"],
    title="Deterministic SIR simulation"
)


def SIR_prop(Y0, parameters):
    """
    Computes the reaction propensities of the SIR model.

    Parameters:
            t: current time
            Y: current population state [S, I, R]
            parameters: model parameters [beta, gamma, N]
        
    Returns: 
        Array of infection and recovery propensities.
    """
    beta, gamma, population = parameters
    s, i, r = Y0
    return np.array([beta*(i/population)*s, gamma*i])

def SIR_stoch():
    """
    Returns the stochiometry matrix of the SIR model.
    Rows: Reactions [S->I, I->R]
    Columns: Population groupings [S, I, R]
    """
    return np.array([[-1, 1, 0],
                     [0, -1, 1]])

t, Y = SSA(SIR_prop, SIR_stoch, SIRY0, tspan, sir_params)
plot_simulation(
    t,
    Y,
    labels=["Susceptible", "Infected", "Recovered"],
    colors=["gold", "red", "green"],
    title="Stochastic SIR simulation"
)

#################### SEIR-model ####################

def SEIR_prop(Y0, parameters):
    """
        Computes the reaction propensities of the SIR model.
    
        Parameters:
                Y0: current population state [S, E, I, R]
                parameters: model parameters
            
        Returns: 
            Array of infection, recovery 
            and progression propensities.
    """
    beta, gamma, population, alfa = parameters
    s, e, i, r = Y0
    return np.array([beta*(i/population)*s, gamma*i, alfa*e])

def SEIR_stoch():
    """
        Returns the stochiometry matrix of the SEIR model.
        Rows: Reactions [S->E, I->R, E->I]
        Columns: Population groupings [S, E, I, R]
    """
    return np.array([[-1, 1, 0, 0], 
                     [0, 0, -1, 1], 
                     [0, -1, 1, 0],])

t, Y = SSA(SEIR_prop, SEIR_stoch, SEIRY0, tspan, seir_params)
plot_simulation(
    t,
    Y,
    labels=["Susceptible", "Exposed", "Infected", "Recovered"],
    colors=["gold", "orange", "red", "green"],
    title="Stochastic SEIR simulation"
)

#################### SEIRD-model ####################

def SEIRD_prop(Y0, parameters):
    """
    Computes the reaction propensities of the SEIRD model.
        
    Parameters:
        Y0: current population state [S, E, I, R, D]
        parameters: model parameters
                
    Returns: 
        Array of infection, recovery, progression 
        and death propensities.
    """
    beta, gamma, population, alfa, mu = parameters
    s, e, i, r, d = Y0
    return np.array([beta*(i/population)*s, gamma*i, alfa*e, mu*i])

def SEIRD_stoch():
    """
        Returns the stochiometry matrix of the SEIRD model.
        Rows: Reactions [S->E, I->R, E->I, I->D]
        Columns: Population groupings [S, E, I, R, D]
     """
    return np.array([[-1, 1, 0, 0, 0],
                     [0, 0, -1, 1, 0], 
                     [0, -1, 1, 0, 0], 
                     [0, 0, -1, 0, 1]])

t, Y = SSA(SEIRD_prop, SEIRD_stoch, SEIRDY0, tspan, seird_params)
plot_simulation(
    t,
    Y,
    labels=["Susceptible", "Exposed", "Infected", "Recovered", "Deceased"],
    colors=["gold", "orange", "red", "green", "grey"],
    title="Stochastic SEIRD simulation"
)

#################### One Dose Vaccination model ####################

def VACC_prop(Y0, parameters):
    """
        Computes the reaction propensities of a vaccination model
        assuming full protection against infection.
            
        Parameters:
            Y0: current population state [S, E, I, R, D, V]
            parameters: model parameters
                    
        Returns: 
            Array of infection, recovery, progression, 
            death  and vaccination propensities.
    """
    beta, gamma, population, alfa, mu, v = parameters
    s, e, i, r, d, vacc = Y0
    return np.array([beta*(i/population)*s, gamma*i, alfa*e, mu*i, v if s > 0 else 0])

def VACC_stoch():
    """
        Returns the stochiometry matrix of the 
        one dose vaccination model.
        Rows: Reactions [S->E, I->R, E->I, I->D, S->V]
        Columns: Population groupings [S, E, I, R, D, V]
    """
    return np.array([[-1, 1, 0, 0, 0, 0], 
                     [0, 0, -1, 1, 0, 0],  
                     [0, -1, 1, 0, 0, 0], 
                     [0, 0, -1, 0, 1, 0], 
                     [-1, 0, 0, 0, 0, 1]])

t, Y = SSA(VACC_prop, VACC_stoch, VACCY0, tspan, vacc_params)
plot_simulation(
    t,
    Y,
    labels=["Susceptible", "Exposed", "Infected", "Recovered", "Deceased", "Vaccinated"],
    colors=["gold", "orange", "red", "green", "grey", "lightblue"],
    title="Stochastic one-dose-vaccination simulation"
)

#################### Two dose vaccination modell ####################

def two_dose_prop(Y0, parameters):
    """
        Computes the reaction propensities of a two dose
        vaccination model with partial protection against infection.
                
        Parameters:
        Y0: current population state [S, E, I, R, D, V1, V2]
            parameters: model parameters
                        
        Returns: 
            Array of propensities for infection, recovery, progression, 
            death, vaccination and breakthrough infections .
    """
    beta, gamma, population, alfa, mu, v1, v2, phi, chi = parameters
    s, e, i, r, d, V1, V2 = Y0
    return np.array([beta*(i/population)*s, gamma*i, alfa*e, mu*i, v1 if s > 0 else 0, v2 if V1 > 0 else 0, beta*V1*(i/population)*(1-phi), beta*V2*(i/population)*(1-chi)])


def two_dose_stoch():
    """
        Returns the stochiometry matrix of the 
        one dose vaccination model.
        Rows: Reactions [S->E, I->R, E->I, I->D,
                        S->V1, V1->V2, V1->E, V2->E]
        Columns: Population groupings [S, E, I, R, D, V1, V2]
    """
    return np.array([[-1, 1, 0, 0, 0, 0, 0], # S->E
                     [0, 0, -1, 1, 0, 0, 0], # I->R
                     [0, -1, 1, 0, 0, 0, 0], # E->I
                     [0, 0, -1, 0, 1, 0, 0], # I->D
                     [-1, 0, 0, 0, 0, 1, 0], # S->V1
                     [0, 0, 0, 0, 0, -1, 1], # V1->V2
                     [0, 1, 0, 0, 0, -1, 0], # V1->E
                     [0, 1, 0, 0, 0, 0, -1]])# V2->E


t, Y = SSA(two_dose_prop, two_dose_stoch, two_doseY0, tspan, two_dose_params)
plot_simulation(
    t,
    Y,
    labels=["Susceptible", "Exposed", "Infected", "Recovered", "Deceased", "Vaccinated 1 dose", "Vaccinated 2 doses"],
    colors=["gold", "orange", "red", "green", "grey", "lightblue", "darkblue"],
    title="Stochastic two-dose-vaccination simulation"
)