from ase.io import read
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.io.trajectory import Trajectory
from ase import units
from mace.calculators import MACECalculator

temperature = 300  # K
timestep = 1.0 * units.fs
nsteps = 200
friction = 0.01

atoms = read("structure.extxyz")

calc = MACECalculator(
    model_paths="../MACE_models/ch64_L1_r6.model",
    device="cuda"
)
atoms.calc = calc

MaxwellBoltzmannDistribution(atoms, temperature_K=temperature)

dyn = Langevin(
    atoms,
    timestep,
    temperature_K=temperature,
    friction=friction
)

traj = Trajectory("md.traj", "w", atoms)

def print_status():
    epot = atoms.get_potential_energy()
    ekin = atoms.get_kinetic_energy()
    temp = ekin / (1.5 * len(atoms) * units.kB)
    print(f"Epot: {epot:.6f}  Ekin: {ekin:.6f}  T: {temp:.2f} K")

dyn.attach(print_status, interval=10)
dyn.attach(traj.write, interval=10)

print("Starting MD...")
dyn.run(nsteps)
traj.close()
print("MD finished")
