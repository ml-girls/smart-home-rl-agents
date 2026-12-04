# data/benchmark

The official SimuHome test set, unchanged: 50 episodes for each of six query types, each in a feasible and an infeasible version (600 files, `<query type>_<feasible|infeasible>_seed_<n>.json`).

Each episode contains the user's request, the initial state of the simulated home (devices, rooms, current time) and a hidden evaluation block: the tool calls the agent is required to make and the goals, i.e. which device must be in which state at which target time.

We use only the scheduling types, feasible version: `qt4-1` (time-based), `qt4-2` (event-based) and `qt4-3` (coordinated). These episodes were never used for training, checkpoint selection or prompt design.
