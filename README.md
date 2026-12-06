# stochastic-epidemic-simulation
An academic project developed as part of the course Numerical Methods and Simulation at Uppsala University.

## Overview
This project uses deterministic and stochastic simulations in order to investigate epidemic dynamics. The project also includes a custom extension of the SEIRD model including two vaccination doses with different levels of protection against infection. The model enables investigation of how vaccination rates and vaccination effectiveness influence epidemic dynamics.

## Implemented models
- SIR: Susceptible, Infected, Recovered
- SEIR: Susceptible, Exposed, Infected, Recovered
- SEIRD: Susceptible, Exposed, Infected, Recovered, Deceased
- Extended epidemic model incorporating multiple vaccination doses

# Methods
- Ordinary differential equations
- Gillespie's stochastic simulation algorithm
- Data visualisation and comparative analysis
- Python, NumPy, SciPy and Matplotlib.

  ## Installation
  Install the required dependencies:
  `pip install -r requirements.txt`

  ## Results
  The simulations illustrate differences between deterministic and stochastic epidemic models, as well as the effects of different vaccination strategies.

  ### Deterministic SIR model
  ![Deterministic SIR](figures/det_sir.png)

  ### Stochastic SIR model
  ![Stochastic SIR](figures/stoch_sir.png)

  ### Two-Dose Vaccination model
  ![Vaccination model](figures/two_dose.png)
