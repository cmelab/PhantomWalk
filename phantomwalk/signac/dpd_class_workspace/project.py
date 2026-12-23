"""Workflow for the flowermd.library.DPD (BaseHOOMDForcefield) signac project."""
from flow import FlowProject
from flow.environment import DefaultSlurmEnvironment
import sys
import gc
import time
import numpy as np
import unyt as u

class ProjectDPD(FlowProject):
    pass


class Borah(DefaultSlurmEnvironment): 
    hostname_pattern = "borah"
    template = "borah.sh"

    @classmethod
    def add_args(cls, parser):
        parser.add_argument(
            "--partition", default="shortgpu-v100", #change partition here for cpu or gpu, run sinfo to get partition names
            help="Specify the partition to submit to."
        )


class Fry(DefaultSlurmEnvironment):
    hostname_pattern = "fry"
    template = "fry.sh"

    @classmethod
    def add_args(cls, parser):
        parser.add_argument(
            "--partition", default="batch",  #batch for p100 or "v100"
            help="Specify the partition to submit to."
        )

def release_forces(sim):
    """Detach this simulation's forces so the same objects can go into the next one."""
    integrator = sim.operations.integrator      # NVE or FIRE, whichever ran last
    if integrator is not None:
        integrator.forces.clear()               # removing a force detaches it from sim

def get_box_length(density,ref_length):
    L = get_target_box_number_density(
            density=density * u.Unit("nm**-3"), n_beads=N
        ).to_value("nm") / ref_length
    return np.broadcast_to(L, (3,)).astype(float)

@ProjectDPD.post(lambda job: job.doc.sampled)
@ProjectDPD.operation( #change gpu and cpu requests here for HPC
    directives={"ngpu": 1, "ncpu": 16, "executable": "python -u"}, name="run"
)
def run(job):
    """Run sweep using the flowermd.library.DPD forcefield class.

    DPD.__init__ builds its own `hoomd.md.pair.DPD` complete with its own
    nlist internally (self.nlist(buffer=self.nlist_buffer, exclusions=
    ["bond"])). Since the pair force + nlist are already fully built inside
    the DPD object, we do NOT build/pass a separate nlist into
    apply_forcefield here.
    """
    import warnings
    warnings.filterwarnings("ignore")
    import hoomd
    import flowermd
    from flowermd.library import LJChain, RandomWalk, PhantomWalk, DPD
    from flowermd.utils import compute_closest_rdf, get_target_box_number_density
    # from <your module> import random_walk_positions_from_bonds

    with job:
        print("------------------------------------")
        print("JOB ID NUMBER:", job.id)
        print("------------------------------------")

        ref_values_dict = {
            "length": 1.0 * u.Unit("nm"),
            "mass": 1.0 * u.Unit("amu"),
            "energy": 1.0 * u.Unit("kJ / mol"),
        }
        job.doc.ref_values = ref_values_dict
        job.doc.forcefield_type = "DPD_class"

        device = hoomd.device.GPU()
        
        t0 = time.perf_counter()
        molecules = LJChain(
                num_mols=[job.sp.num_mols],
                lengths=[job.sp.lengths],
                bead_sequence=["_A"],
                bead_mass={"_A": 1.0},
                bond_lengths={"_A-_A": 1.0},
                identify_connections=False,
        )
        t1 = time.perf_counter()
        
        system = RandomWalk(
                molecules=molecules,
                density=(job.sp.density[0]) * u.Unit("nm**-3"),
                bond_length=job.sp.bond_r0,
                base_units=ref_values_dict,
                seed=job.sp.seed[0],
        )
        t2 = time.perf_counter()
        base_snap = system.hoomd_snapshot
        t3 = time.perf_counter()

        base_forcefield = DPD(
                A=job.sp.A,
                gamma=job.sp.gamma,
                kT=job.sp.kT,
                r_cut=job.sp.r_cut,
                beads=["_A"],
                bonds={"_A-_A":{"k":job.sp.bond_k, "r0":job.sp.bond_r0}},
                nlist=hoomd.md.nlist.Cell,
                nlist_buffer=job.sp.nlist_buffer,
        )
        forces = forcefield.hoomd_forces 
        t4 = time.perf_counter()

        bonds = np.asarray(snap.bonds.group, dtype=np.int64)
        N = snap.particles.N
        bond_length = job.sp.bond_r0 / ref_nm 
       
        #check once
        assert np.allclose(snap.configuration.box[:3], box_for(job.sp.density[0]), rtol=1e-5)
       
        job.doc.build_times = {"mbuild": t1 - t0, "walk": t2 - t1, "snapshot": t3 - t2, "ff": t4 - t3}
        del molecules, system
        gc.collect()

        for d in job.sp.density:
            L = get_box_length(d,ref_nm)
            snap.configuration.box = [L[0], L[1], L[2], 0, 0, 0]
            print(f"job {job.id}, N = {N}, d = {d}, box = {L}")
            
            total_times = []
            sim_times = []
            closest = []
            all_succeeded = True
            print(f"Running job {job.id}, N = {job.sp.num_mols*job.sp.lengths}, d = {d}")
            
            for s in job.sp.seed:
                print("running seed ", s)
                t5 = time.perf_counter()
                
                try:
                #rewalk snap with seed
                    t5 = time.perf_counter()
                    snap.particles.position = random_walk_positions_from_bonds(
                    bonds, N, bond_length, L, rng=np.random.default_rng(s)).astype(np.float32)
                    snap.particles.image = np.zeros((N, 3), dtype=np.int32)
                    t6 = time.perf_counter()
                    sim = PhantomWalk(
                        initial_state=snap,
                        forcefield=forces,
                        gsd_write_freq=job.sp.gsd_write_freq,
                        log_write_freq=job.sp.log_write_freq,
                        n_steps_dpd=job.sp.dpd_steps,
                        n_steps_fire=job.sp.fire_steps,
                        write_at_start=job.sp.write_at_start,
                        seed=s,
                        device=device,
                        run_now=False,
                    )
                    t7 = time.perf_counter()
                    sim.run_NVE(n_steps=job.sp.dpd_steps, write_at_start=job.sp.write_at_start)
                    sim.run_FIRE(n_steps=job.sp.fire_steps)
                    t8 = time.perf_counter()
                    sim.flush_writers()
                    total_times.append(t8-t0)
                    sim_times.append(t8 - t7)
                    closest.append(sim.particle_separation)
                except RuntimeError as e:
                    all_succeeded = False
                    print("This data set failed.")
                    print(
                        f"This data set failed | job={job.id} | seed={s} | "
                        f"{type(e).__name__}: {e}",
                        flush=True,
                    )
                    traceback.print_exc(file=sys.stdout)  # full stack trace
                    sys.stdout.flush()
                finally:
                    if sim is not None:
                        release_forces(sim)          # runs even if this seed failed
                    sim = None
                    gc.collect()

            if all_succeeded and total_times:
                job.doc.density.append(d)
                job.doc.mean_total_time.append(np.mean(total_times))
                job.doc.std_total_time.append(np.std(total_times))
                job.doc.mean_sim_time.append(np.mean(sim_times))
                job.doc.std_sim_time.append(np.std(sim_times))
                job.doc.mean_closest_particle.append(np.mean(closest))
                job.doc.std_closest_particle.append(np.std(closest))
                job.doc.all_success.append(True)
            else:
                job.doc.density.append(d)
                job.doc.all_success.append(False)

        job.doc.runs += 1
        job.doc.sampled = True


if __name__ == "__main__":
    ProjectDPD(environment=Fry).main() #for HPC, update ProjectXML(environment=Borah)/Fry).main()
