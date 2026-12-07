"""Workflow for the XML-forcefield (Bead_Spring_DPD) signac project."""
from flow import FlowProject
from flow.environment import DefaultSlurmEnvironment


class ProjectXML(FlowProject):
    pass


class Borah(DefaultSlurmEnvironment):
    hostname_pattern = "borah"
    template = "borah.sh"

    @classmethod
    def add_args(cls, parser):
        parser.add_argument(
            "--partition", default="shortgpu-v100", # change partition here for cpu or gpu, run sinfo to get partition names
            help="Specify the partition to submit to."
        )


class Fry(DefaultSlurmEnvironment):
    hostname_pattern = "fry"
    template = "fry.sh"

    @classmethod
    def add_args(cls, parser):
        parser.add_argument(
            "--partition", default="batch", #batch for p100 or "v100"
            help="Specify the partition to submit to."
        )

@ProjectXML.post(lambda job: job.doc.sampled)
@ProjectXML.operation( #change gpu and cpu requests here for HPC
    directives={"ngpu": 1, "ncpu": 16, "executable": "python -u"}, name="run"
)
def run(job):
    """Run sweep using the fixed Bead_Spring_DPD GMSO XML forcefield."""
    import warnings
    warnings.filterwarnings("ignore")
    import time
    import hoomd
    import numpy as np
    import unyt as u
    from flowermd.library import LJChain, RandomWalk, PhantomWalk
    from flowermd.library.forcefields import Bead_Spring_DPD

    with job:
        print("------------------------------------")
        print("JOB ID NUMBER:", job.id)
        print("------------------------------------")

        ref_values_dict = {
            "length": 1.0 * u.Unit("nm"),
            "mass": 1.0 * u.Unit("amu"),
            "energy": 1.0 * u.Unit("kJ / mol"), #needs to match xml units
        }
        job.doc.ref_values = ref_values_dict
        job.doc.forcefield_type = "Bead_Spring_DPD_xml"

        for d in job.sp.density:
            total_times = []
            mbuild_times = []
            gmso_times = []
            sim_times = []
            closest = []
            all_succeeded = True
            print(f"Running job {job.id}, N = {job.sp.num_mols*job.sp.lengths}, d = {d}")
            for s in job.sp.seed:
                start_time = time.perf_counter()
                molecules = LJChain(
                    num_mols=[job.sp.num_mols],
                    lengths=[job.sp.lengths],
                    bead_sequence=["_A"],
                    bead_mass={"_A": 1.0},
                    bond_lengths={"_A-_A": job.sp.bond_r0},
                    identify_connections=False,
                )
                mbuild_times.append(time.perf_counter() - start_time)

                system = RandomWalk(
                    molecules=molecules,
                    density=d * u.Unit("nm**-3"),
                    bond_length=job.sp.bond_r0,
                    base_units=ref_values_dict,
                    seed=s,
                )

                nlist = hoomd.md.nlist.Cell(buffer=job.sp.nlist_buffer, exclusions=["bond"])
                gmso_start = time.perf_counter()
                system.apply_forcefield(
                    force_field=Bead_Spring_DPD(),
                    r_cut=job.sp.r_cut,
                    kT=job.sp.kT,
                    speedup_by_molgraph=True,
                    speedup_by_moltag=False,
                    nlist=nlist,
                )
                gmso_times.append(time.perf_counter() - gmso_start)

                try:
                    sim_start = time.perf_counter()
                    sim = PhantomWalk(
                        initial_state=system.hoomd_snapshot,
                        forcefield=system.hoomd_forcefield,
                        gsd_write_freq=job.sp.gsd_write_freq,
                        log_write_freq=job.sp.log_write_freq,
                        n_steps_dpd=job.sp.dpd_steps,
                        n_steps_fire=job.sp.fire_steps,
                        write_at_start=job.sp.write_at_start,
                        seed=s,
                    )
                    end_time = time.perf_counter()
                    print("Total time:", end_time - start_time)
                    total_times.append(end_time - start_time)
                    sim_times.append(end_time - sim_start)
                    closest.append(sim.particle_separation)
                except RuntimeError:
                    all_succeeded = False
                    print("This data set failed.")

            if all_succeeded and total_times:
                job.doc.density.append(d)
                job.doc.mean_total_time.append(np.mean(total_times))
                job.doc.std_total_time.append(np.std(total_times))
                job.doc.mean_mbuild_time.append(np.mean(mbuild_times))
                job.doc.std_mbuild_time.append(np.std(mbuild_times))
                job.doc.mean_gmso_time.append(np.mean(gmso_times))
                job.doc.std_gmso_time.append(np.std(gmso_times))
                job.doc.mean_sim_time.append(np.mean(sim_times))
                job.doc.std_sim_time.append(np.std(sim_times))
                job.doc.mean_closest_particle.append(np.mean(closest))
                job.doc.std_closest_particle.append(np.std(closest))
                job.doc.all_success.append(True)
            else:
                job.doc.all_success.append(False)

        dpd_params = next(iter(system.gmso_system.pairpotential_types))
        bond_params = next(iter(system.gmso_system.bond_types))
        job.doc.dpd_params = dpd_params.parameters
        job.doc.bond_params = bond_params.parameters
        job.doc.runs += 1
        job.doc.sampled = True


if __name__ == "__main__":
    ProjectXML().main() #for HPC, update ProjectXML(environment=Borah)/Fry).main()
